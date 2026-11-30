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
LOCATION = os.getenv("GCP_LOCATION", "global").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def _create_vertex_client() -> genai.Client:
    if LOCATION == "global":
        base_url = "https://aiplatform.googleapis.com"
    else:
        base_url = "https://" + LOCATION + "-aiplatform.googleapis.com"

    return genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        http_options=types.HttpOptions(base_url=base_url),
    )


client = _create_vertex_client()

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
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        if not resp.text:
            raise RuntimeError("Empty response from '" + model_name + "' on Vertex AI.")
        return resp.text
    except Exception as vertex_err:
        if api_key_client is not None:
            key_msg = (
                "[AI] Vertex AI returned %s for '%s'; retrying via GEMINI_API_KEY..."
                % (type(vertex_err).__name__, model_name)
            )
            logger.warning(key_msg)
            logs.append(key_msg)
            resp = api_key_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if not resp.text:
                raise RuntimeError("Empty response from '" + model_name + "' via API key.")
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

    msg = "[AI] Sending request to selected model '%s' (thinking=%s, location=%s)..." % (
        requested_model,
        thinking_level,
        LOCATION,
    )
    logger.info(msg)
    logs.append(msg)

    # 1. Try the exact requested Gemini 4 model first (Carbon, Neon, Argon, or Hydrogen)
    try:
        text = _generate_single_model(requested_model, prompt, config, logs)
        ok_msg = "[AI] Model '%s' responded successfully." % requested_model
        logger.info(ok_msg)
        logs.append(ok_msg)
        return text, requested_model, ""
    except Exception as e:
        warn_msg = "[AI] Model '%s' unavailable (%s: %s)." % (
            requested_model,
            type(e).__name__,
            str(e),
        )
        logger.warning(warn_msg)
        logs.append(warn_msg)

    # 2. Honest Gemini 4 fallback chain (Carbon/Neon -> Argon -> Hydrogen)
    fallback_candidates = []
    if requested_model in ("gemini-4-carbon", "gemini-4-neon"):
        fallback_candidates.append("gemini-4-argon")
    if requested_model != DEFAULT_FREE_MODEL:
        fallback_candidates.append(DEFAULT_FREE_MODEL)

    last_error: Optional[Exception] = None
    for fb_model in fallback_candidates:
        sw_msg = "[AI] Switching to fallback model '%s'..." % fb_model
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
                "Model '%s' was unavailable on your GCP project/quota. Switched to '%s'."
                % (requested_model, fb_model)
            )
            ok_fb = "[AI] Fallback model '%s' responded successfully." % fb_model
            logger.info(ok_fb)
            logs.append(ok_fb)
            return text, fb_model, notice
        except Exception as fb_err:
            last_error = fb_err
            err_fb = "[AI] Fallback model '%s' failed (%s: %s)." % (
                fb_model,
                type(fb_err).__name__,
                str(fb_err),
            )
            logger.warning(err_fb)
            logs.append(err_fb)

    raise RuntimeError("All Gemini 4 models failed. Last error: " + str(last_error))


def analyze_stocks_with_gemini(
    candidates: List[dict],
    market_trend: dict,
    logs: List[str],
    model_name: str = "gemini-4-argon",
) -> Tuple[Dict[str, StockAnalysis], str, str]:
    if not candidates:
        return {}, model_name, ""

    thinking_level = "LOW" if model_name == "gemini-4-carbon" else "MEDIUM"

    prompt = (
        "You are an elite intraday & swing trading risk manager.\n"
        "Overall Market Index Trend: " + json.dumps(market_trend) + "\n\n"
        "Each stock below has exact Python-calculated technicals:\n"
        "RVOL, Momentum %, Above VWAP, RSI 14, EMA 9 > EMA 20, PDH/PDL Breakout, "
        "Support/Resistance, ATR%, Spread Liquidity, and News.\n\n"
        "Rules:\n"
        "1. 'INTRADAY' (Same day): Needs strong RVOL (>=1.5x), Above VWAP (for BUY) or Below VWAP (for SHORT), EMA 9/20 alignment, and catalyst.\n"
        "2. 'DELIVERY_SWING' (Hold 2-3 days): MUST be direction='BUY' ONLY, EMA 9 > EMA 20, RSI between 50-70, and catalyst for 3.5%+ move.\n"
        "3. 'AVOID': Anything with ~50% coin-flip odds, weak volume, or traps.\n"
        "4. STRICT RULE: Only assign win_probability >= 75 to A+ high-conviction trades. Give <= 50 to average setups.\n"
        "5. Keep 'reason' to 1 short plain-English sentence.\n\n"
        "Return ONLY valid JSON matching this exact structure:\n"
        "{\n"
        '  "analyses": [\n'
        "    {\n"
        '      "ticker": "RELIANCE",\n'
        '      "trade_style": "INTRADAY",\n'
        '      "direction": "BUY",\n'
        '      "win_probability": 78,\n'
        '      "reason": "Strong 2.1x RVOL breakout above VWAP and PDH with bullish Nifty trend."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Candidates Data:\n" + json.dumps(candidates)
    )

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
        raw_ticker = item.get("ticker") or ""
        clean_ticker = raw_ticker.replace(".NS", "").strip()
        raw_style = item.get("trade_style", "AVOID")
        raw_dir = item.get("direction", "AVOID")
        raw_reason = item.get("reason") or "Technical & news evaluation"

        parsed = StockAnalysis(
            ticker=clean_ticker,
            trade_style=raw_style if raw_style in ("INTRADAY", "DELIVERY_SWING", "AVOID") else "AVOID",
            direction=raw_dir if raw_dir in ("BUY", "SHORT", "AVOID") else "AVOID",
            win_probability=int(item.get("win_probability", 50)),
            reason=raw_reason,
        )
        result[parsed.ticker] = parsed

    logs.append("[AI] Parsed %d stock verdicts from '%s'." % (len(result), actual_model))
    return result, actual_model, switch_notice


def ask_emergency_trade_advisor(
    user_question: str,
    live_stock_context: dict,
    model_name: str = "gemini-4-argon",
) -> dict:
    chat_logs: List[str] = []
    logger.info("[CHAT] Emergency question received (model='%s'): %s", model_name, user_question)

    prompt = (
        "You are an emergency real-time trading risk manager helping a trader on Groww.\n"
        'Trader\'s Urgent Situation: "' + user_question + '"\n'
        "Live Technical Snapshot of Mentioned Stock(s): " + json.dumps(live_stock_context) + "\n\n"
        "Give a direct, no-nonsense answer in 3 short bullet points:\n"
        "1. VERDICT: Start with [HOLD], [SELL / EXIT NOW], or [KEEP STOP-LOSS AT X].\n"
        "2. WHY: Explain using live VWAP, Support/PDL, EMA9/20, and RVOL from the snapshot.\n"
        "3. GROWW REMINDER: Mention exact price invalidation level (and 3:20 PM IST auto-square-off if intraday)."
    )

    try:
        answer_text, actual_model, switch_notice = _call_gemini_with_hydrogen_fallback(
            prompt=prompt,
            requested_model=model_name,
            logs=chat_logs,
            thinking_level="LOW",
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
        logger.error("[CHAT] Error (%s): %s", type(e).__name__, str(e))
        return {
            "answer": "",
            "model_used": model_name,
            "notice": "",
            "logs": chat_logs,
            "error": "AI Advisor is temporarily unavailable (%s). Please try again." % type(e).__name__,
        }