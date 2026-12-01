import os
import json
import logging
import urllib.request
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel
from google import genai
from google.genai import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stockapp")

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
        http_options=types.HttpOptions(base_url=base_url, timeout=35000),
    )


client = _create_vertex_client()

api_key_client: Optional[genai.Client] = (
    genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=35000))
    if GEMINI_API_KEY
    else None
)


class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str


def _build_config(
    model_name: str,
    thinking_level: str = "LOW",
    json_mode: bool = True,
) -> types.GenerateContentConfig:
    model_key = model_name.lower().strip()
    valid_levels = GEMINI_4_MODELS.get(model_key, ("LOW", "MEDIUM", "HIGH"))
    chosen_level = thinking_level.upper()
    if chosen_level not in valid_levels:
        chosen_level = "LOW"

    # 8192 gives plenty of room for thinking + full JSON without triggering continuation hangs
    kwargs: dict = {
        "thinking_config": types.ThinkingConfig(thinking_level=chosen_level),
        "max_output_tokens": 8192,
        "temperature": 0.1,
        "response_mime_type": "application/json" if json_mode else "text/plain",
    }

    return types.GenerateContentConfig(**kwargs)


def _safe_parse_json_list(text_resp: str) -> List[dict]:
    """
    Safely parses Gemini JSON output. Even if output was truncated mid-string,
    extracts all valid {...} stock objects so JSONDecodeError NEVER happens.
    """
    cleaned = text_resp.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    try:
        raw_data = json.loads(cleaned)
        if isinstance(raw_data, dict):
            return raw_data.get("analyses", [])
        if isinstance(raw_data, list):
            return raw_data
    except json.JSONDecodeError:
        pass

    # Fallback: salvage every complete {...} stock object using regex
    salvaged = []
    for match in re.finditer(r"\{[^{}]+\}", cleaned):
        try:
            obj = json.loads(match.group(0))
            if "ticker" in obj:
                salvaged.append(obj)
        except Exception:
            continue
    return salvaged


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
    thinking_level: str = "LOW",
    json_mode: bool = True,
) -> Tuple[str, str, str]:
    requested_model = requested_model.strip().lower()
    if requested_model not in GEMINI_4_MODELS:
        requested_model = "gemini-4-argon"

    config = _build_config(
        requested_model,
        thinking_level=thinking_level,
        json_mode=json_mode,
    )

    msg = "[AI] Sending request to '%s' (thinking=%s)..." % (
        requested_model,
        thinking_level,
    )
    logger.info(msg)
    logs.append(msg)

    try:
        text = _generate_single_model(requested_model, prompt, config, logs)
        ok_msg = "[AI] Model '%s' responded successfully." % requested_model
        logger.info(ok_msg)
        logs.append(ok_msg)
        return text, requested_model, ""
    except Exception as e:
        warn_msg = "[AI] Model '%s' unavailable (%s)." % (
            requested_model,
            type(e).__name__,
        )
        logger.warning(warn_msg)
        logs.append(warn_msg)

    if requested_model != DEFAULT_FREE_MODEL:
        sw_msg = "[AI] Switching to lower default model '%s'..." % DEFAULT_FREE_MODEL
        logger.warning(sw_msg)
        logs.append(sw_msg)

        fb_config = _build_config(
            DEFAULT_FREE_MODEL,
            thinking_level="LOW",
            json_mode=json_mode,
        )
        try:
            text = _generate_single_model(DEFAULT_FREE_MODEL, prompt, fb_config, logs)
            notice = (
                "Model '%s' did not return a response. Switched to lower default model '%s'."
                % (requested_model, DEFAULT_FREE_MODEL)
            )
            ok_fb = "[AI] Default model '%s' responded successfully." % DEFAULT_FREE_MODEL
            logger.info(ok_fb)
            logs.append(ok_fb)
            return text, DEFAULT_FREE_MODEL, notice
        except Exception as fb_err:
            err_fb = "[AI] Fallback '%s' also failed (%s)." % (
                DEFAULT_FREE_MODEL,
                type(fb_err).__name__,
            )
            logger.warning(err_fb)
            logs.append(err_fb)
            raise RuntimeError(
                "Neither '%s' nor '%s' responded in time." % (requested_model, DEFAULT_FREE_MODEL)
            )

    raise RuntimeError("Model '%s' did not respond in time." % requested_model)


def analyze_stocks_with_gemini(
    candidates: List[dict],
    market_trend: dict,
    logs: List[str],
    model_name: str = "gemini-4-argon",
) -> Tuple[Dict[str, StockAnalysis], str, str]:
    if not candidates:
        return {}, model_name, ""

    compact_candidates = [
        {
            "ticker": c["ticker"],
            "price": c["price"],
            "rvol": c["rvol"],
            "momentum_pct": c["momentum_pct"],
            "above_vwap": c["above_vwap"],
            "rsi_14": c["rsi_14"],
            "ema_bullish": c["ema_bullish"],
            "pdh_breakout": c["pdh_breakout"],
            "pdl_breakdown": c["pdl_breakdown"],
            "atr_pct": c["atr_pct"],
            "quant_score": c["quant_score"],
            "headlines": c.get("headlines", []),
        }
        for c in candidates
    ]

    prompt = (
        "You are an elite intraday & swing trading risk manager.\n"
        "Market Index Trend: " + json.dumps(market_trend) + "\n\n"
        "Rules:\n"
        "1. 'INTRADAY' (Same day): Needs RVOL >=1.5x, Above VWAP (BUY) or Below VWAP (SHORT), EMA alignment, and catalyst.\n"
        "2. 'DELIVERY_SWING' (Hold 2-3 days): MUST be direction='BUY' ONLY, ema_bullish=True, RSI 50-70, and catalyst.\n"
        "3. 'AVOID': Coin-flip setups, weak volume, or traps.\n"
        "4. STRICT RULE: Only assign win_probability >= 75 to A+ setups. Give <= 50 to average setups.\n"
        "5. Keep 'reason' under 15 words (plain text, no quotes inside reason).\n\n"
        "Return ONLY valid JSON matching:\n"
        '{"analyses": [{"ticker": "RELIANCE", "trade_style": "INTRADAY", "direction": "BUY", "win_probability": 78, "reason": "Short reason."}]}\n\n'
        "Candidates:\n" + json.dumps(compact_candidates)
    )

    text_resp, actual_model, switch_notice = _call_gemini_with_hydrogen_fallback(
        prompt=prompt,
        requested_model=model_name,
        logs=logs,
        thinking_level="LOW",
        json_mode=True,
    )

    items = _safe_parse_json_list(text_resp)

    result: Dict[str, StockAnalysis] = {}
    for item in items:
        raw_ticker = str(item.get("ticker") or "").replace(".NS", "").strip()
        if not raw_ticker:
            continue
        raw_style = item.get("trade_style", "AVOID")
        raw_dir = item.get("direction", "AVOID")
        raw_reason = str(item.get("reason") or "Technical & news evaluation")

        parsed = StockAnalysis(
            ticker=raw_ticker,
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
            json_mode=False,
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
            "error": "AI Advisor timed out or is busy (%s). Please try again." % type(e).__name__,
        }
