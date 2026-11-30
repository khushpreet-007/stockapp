import os
import json
import logging
import urllib.request
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel
from google import genai
from google.genai import types

# Configure clean structured logging for Cloud Run
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stockapp")

# Distinct Gemini 4 models and their supported thinking levels
GEMINI_4_MODELS: Dict[str, Tuple[str, ...]] = {
    "gemini-4-carbon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-neon": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
    "gemini-4-argon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-hydrogen": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
}

DEFAULT_FREE_MODEL = "gemini-4-hydrogen"


def _get_gcp_project_id() -> str:
    for env_var in ("PROJECT_ID", "GOOGLE_CLOUD_PROJECT"):
        proj = os.getenv(env_var, "").strip()
        if proj:
            return proj
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception:
        return ""


PROJECT_ID = _get_gcp_project_id()
# Gemini 4 models on Vertex AI are served on 'global', 'us', or 'eu'
LOCATION = os.getenv("GCP_LOCATION", "global").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def _create_vertex_client() -> genai.Client:
    """
    Creates the Vertex AI client and explicitly sets https://aiplatform.googleapis.com
    when location='global' to prevent the HTML 404 (global-aiplatform) routing bug.
    """
    if LOCATION == "global":
        base_url = "https://aiplatform.googleapis.com"
    else:
        base_url = f"https://{LOCATION}-aiplatform.googleapis.com"

    return genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        http_options=types.HttpOptions(base_url=base_url),
    )


client = _create_vertex_client()

# Optional Gemini Developer API client if GEMINI_API_KEY is set in environment
api_key_client: Optional[genai.Client] = (
    genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
)


class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str


class StockAnalysisBatch(BaseModel):
    analyses: List[StockAnalysis]


def _build_config(
    model_name: str,
    thinking_level: str = "MEDIUM",
    json_schema: Optional[type] = None,
) -> types.GenerateContentConfig:
    model_key = model_name.lower().strip()
    valid_levels = GEMINI_4_MODELS.get(model_key, ("LOW", "MEDIUM", "HIGH"))
    chosen_level = thinking_level.upper()
    if chosen_level not in valid_levels:
        chosen_level = "MEDIUM"

    # Gemini 4 models use thinking_config (and ignore temperature).
    # Thinking tokens count toward max_output_tokens, so we allocate ample headroom.
    kwargs: dict = {
        "thinking_config": types.ThinkingConfig(thinking_level=chosen_level),
        "max_output_tokens": 32768,
    }

    if json_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = json_schema
    else:
        kwargs["response_mime_type"] = "text/plain"

    return types.GenerateContentConfig(**kwargs)


def _generate_single_model(
    model_name: str,
    prompt: str,
    config: types.GenerateContentConfig,
    logs: List[str],
) -> str:
    """Calls Vertex AI first; if GEMINI_API_KEY is configured and Vertex fails, retries via API key."""
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        if not resp.text:
            raise RuntimeError(f"Empty response from '{}' on Vertex AI.")
        return resp.text
    except Exception as vertex_err:
        if api_key_client is not None:
            key_msg = (
                f"[AI] Vertex AI returned {type(vertex_err).__name__} for '{}'; "
                f"retrying '{}' via GEMINI_API_KEY..."
            )
            logger.warning(key_msg)
            logs.append(key_msg)
            resp = api_key_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if not resp.text:
                raise RuntimeError(f"Empty response from '{}' via API key.")
            return resp.text
        raise vertex_err


def _call_gemini_with_hydrogen_fallback(
    prompt: str,
    requested_model: str,
    logs: List[str],
    thinking_level: str = "MEDIUM",
    json_schema: Optional[type] = None,
) -> Tuple[str, str, str]:
    requested_model = requested_model.strip().lower()
    if requested_model not in GEMINI_4_MODELS:
        requested_model = "gemini-4-argon"

    config = _build_config(
        requested_model,
        thinking_level=thinking_level,
        json_schema=json_schema,
    )

    msg = f"[AI] Sending request to selected model '{}' (thinking={thinking_level}, location={LOCATION})..."
    logger.info(msg)
    logs.append(msg)

    # 1. Try the exact requested Gemini 4 model first (Carbon, Neon, Argon, or Hydrogen)
    try:
        text = _generate_single_model(requested_model, prompt, config, logs)
        ok_msg = f"[AI] Model '{}' responded successfully."
        logger.info(ok_msg)
        logs.append(ok_msg)
        return text, requested_model, ""
    except Exception as e:
        warn_msg = f"[AI] Model '{}' unavailable ({type(e).__name__}: {e})."
        logger.warning(warn_msg)
        logs.append(warn_msg)

    # 2. Build honest Gemini 4 fallback order (e.g., Carbon/Neon -> Argon -> Hydrogen)
    fallback_candidates = []
    if requested_model in ("gemini-4-carbon", "gemini-4-neon"):
        fallback_candidates.append("gemini-4-argon")
    if requested_model != DEFAULT_FREE_MODEL:
        fallback_candidates.append(DEFAULT_FREE_MODEL)

    last_error: Optional[Exception] = None
    for fb_model in fallback_candidates:
        sw_msg = f"[AI] Switching to fallback model '{fb_model}'..."
        logger.warning(sw_msg)
        logs.append(sw_msg)

        fb_config = _build_config(
            fb_model,
            thinking_level="LOW",
            json_schema=json_schema,
        )
        try:
            text = _generate_single_model(fb_model, prompt, fb_config, logs)
            notice = (
                f"Model '{}' was unavailable on your GCP project/quota. "
                f"Switched to '{fb_model}'."
            )
            ok_fb = f"[AI] Fallback model '{fb_model}' responded successfully."
            logger.info(ok_fb)
            logs.append(ok_fb)
            return text, fb_model, notice
        except Exception as fb_err:
            last_error = fb_err
            err_fb = f"[AI] Fallback model '{fb_model}' failed ({type(fb_err).__name__}: {fb_err})."
            logger.warning(err_fb)
            logs.append(err_fb)

    raise RuntimeError(
        f"All Gemini 4 models failed. Last error: {last_error}"
    )


def analyze_stocks_with_gemini(
    candidates: List[dict],
    market_trend: dict,
    logs: List[str],
    model_name: str = "gemini-4-argon",
) -> Tuple[Dict[str, StockAnalysis], str, str]:
    if not candidates:
        return {}, model_name, ""

    # Use LOW thinking for Carbon so Cloud Run requests stay fast and responsive;
    # MEDIUM for Neon, Argon, and Hydrogen.
    thinking_level = "LOW" if model_name == "gemini-4-carbon" else "MEDIUM"

    prompt = f"""You are an elite intraday & swing trading risk manager.
Overall Market Index Trend: {json.dumps(market_trend)}

Each stock below has exact Python-calculated technicals:
RVOL, Momentum %, Above VWAP, RSI 14, EMA 9 > EMA 20, PDH/PDL Breakout, Support/Resistance, ATR%, Spread Liquidity, and News.

Rules:
1. 'INTRADAY' (Same day): Needs strong RVOL (>=1.5x), Above VWAP (for BUY) or Below VWAP (for SHORT), EMA 9/20 alignment, and catalyst.
2. 'DELIVERY_SWING' (Hold 2-3 days): MUST be direction='BUY' ONLY, EMA 9 > EMA 20, RSI between 50-70, and catalyst for 3.5%+ move.
3. 'AVOID': Anything with ~50% coin-flip odds, weak volume, or traps.
4. STRICT RULE: Only assign win_probability >= 75 to A+ high-conviction trades. Give <= 50 to average setups.
5. Keep 'reason' to 1 short plain-English sentence.

Return ONLY valid JSON matching this exact structure:
{{
  "analyses": [
    {{
      "ticker": "RELIANCE",
      "trade_style": "INTRADAY",
      "direction": "BUY",
      "win_probability": 78,
      "reason": "Strong 2.1x RVOL breakout above VWAP and PDH with bullish Nifty trend."
    }}
  ]
}}

Candidates Data:
{json.dumps(candidates)}
"""

    text_resp, actual_model, switch_notice = _call_gemini_with_hydrogen_fallback(
        prompt=prompt,
        requested_model=model_name,
        logs=logs,
        thinking_level=thinking_level,
        json_schema=StockAnalysisBatch,
    )

    raw_data = json.loads(text_resp)
    items = raw_data.get("analyses", raw_data) if isinstance(raw_data, dict) else raw_data

    result: Dict[str, StockAnalysis] = {}
    for item in items:
        parsed = StockAnalysis(
            ticker=str(item.get("ticker", "")).replace(".NS", "").strip(),
            trade_style=(
                item.get("trade_style", "AVOID")
                if item.get("trade_style") in ("INTRADAY", "DELIVERY_SWING", "AVOID")
                else "AVOID"
            ),
            direction=(
                item.get("direction", "AVOID")
                if item.get("direction") in ("BUY", "SHORT", "AVOID")
                else "AVOID"
            ),
            win_probability=int(item.get("win_probability", 50)),
            reason=str(item.get("reason", "Technical & news evaluation")),
        )
        result[parsed.ticker] = parsed

    logs.append(f"[AI] Parsed {len(result)} stock verdicts from '{}'.")
    return result, actual_model, switch_notice


def ask_emergency_trade_advisor(
    user_question: str,
    live_stock_context: dict,
    model_name: str = "gemini-4-argon",
) -> dict:
    chat_logs: List[str] = []
    logger.info(f"[CHAT] Emergency question received (model='{}'): {}")

    prompt = f"""You are an emergency real-time trading risk manager helping a trader on Groww.
Trader's Urgent Situation: "{}"
Live Technical Snapshot of Mentioned Stock(s): {json.dumps(live_stock_context)}

Give a direct, no-nonsense answer in 3 short bullet points:
1. VERDICT: Start with [HOLD], [SELL / EXIT NOW], or [KEEP STOP-LOSS AT X].
2. WHY: Explain using live VWAP, Support/PDL, EMA9/20, and RVOL from the snapshot.
3. GROWW REMINDER: Mention exact price invalidation level (and 3:20 PM IST auto-square-off if intraday).
"""

    try:
        answer_text, actual_model, switch_notice = _call_gemini_with_hydrogen_fallback(
            prompt=prompt,
            requested_model=model_name,
            logs=chat_logs,
            thinking_level="LOW",  # Fast real-time latency for emergency trading chat
            json_schema=None,
        )
        return {
            "answer": answer_text,
            "model_used": actual_model,
            "notice": switch_notice,
            "logs": chat_logs,
            "error": "",
        }
    except Exception as e:
        logger.error(f"[CHAT] Error ({type(e).__name__}): {e}")
        return {
            "answer": "",
            "model_used": model_name,
            "notice": "",
            "logs": chat_logs,
            "error": f"AI Advisor is temporarily unavailable ({type(e).__name__}). Please try again.",
        }