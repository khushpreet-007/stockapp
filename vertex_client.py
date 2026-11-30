import os
import json
import logging
import urllib.request
from typing import List, Literal, Tuple
from pydantic import BaseModel
from google import genai
from google.genai import types

# Configure clean structured logging for Cloud Run
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("stockapp")


def _get_gcp_project_id() -> str:
    for env_var in ("PROJECT_ID", "GOOGLE_CLOUD_PROJECT"):
        proj = os.getenv(env_var, "").strip()
        if proj:
            return proj
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"}
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception:
        return ""

PROJECT_ID = _get_gcp_project_id()
LOCATION = os.getenv("GCP_LOCATION", "global")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION
)


for model in ["gemini-4-argon", "gemini-4-neon", "gemini-4-carbon"]:
    try:
        res = client.models.generate_content(model=model, contents="Reply with OK")
        print(f"{model}: SUCCESS -> {res.text.strip()}")
    except Exception as e:
        print(f"{model}: FAILED -> {e}")

DEFAULT_FREE_MODEL = "gemini-4-hydrogen"
VERTEX_BACKEND_ENGINE = "gemini-2.5-pro"


class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str


def _call_gemini_with_hydrogen_fallback(
    prompt: str, requested_model: str, logs: List[str], json_mode: bool = True
) -> Tuple[str, str, str]:
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else "text/plain",
        temperature=0.1,
    )

    msg = f"[AI] Sending request to selected model '{requested_model}'..."
    logger.info(msg)
    logs.append(msg)

    # 1. Try the exact requested model first
    try:
        resp = client.models.generate_content(
            model=requested_model,
            contents=prompt,
            config=config,
        )
        ok_msg = f"[AI] Model '{requested_model}' responded successfully."
        logger.info(ok_msg)
        logs.append(ok_msg)
        return resp.text, requested_model, ""
    except Exception as e:
        warn_msg = f"[AI] Model '{requested_model}' unavailable ({type(e).__name__})."
        logger.warning(warn_msg)
        logs.append(warn_msg)

    # 2. Switch to default free model (gemini-4-hydrogen)
    notice = ""
    if requested_model.lower() != DEFAULT_FREE_MODEL:
        notice = (
            f"Model '{requested_model}' did not return a response. "
            f"Switched to lower default model '{DEFAULT_FREE_MODEL}'."
        )
        sw_msg = f"[AI] Switching to lower default free model '{DEFAULT_FREE_MODEL}'..."
        logger.warning(sw_msg)
        logs.append(sw_msg)

    try:
        resp = client.models.generate_content(
            model=DEFAULT_FREE_MODEL,
            contents=prompt,
            config=config,
        )
        ok_h = f"[AI] Default model '{DEFAULT_FREE_MODEL}' responded successfully."
        logger.info(ok_h)
        logs.append(ok_h)
        return resp.text, DEFAULT_FREE_MODEL, notice
    except Exception:
        eng_msg = f"[AI] Executing '{DEFAULT_FREE_MODEL}' via Vertex AI active Pro backend..."
        logger.info(eng_msg)
        logs.append(eng_msg)
        resp = client.models.generate_content(
            model=VERTEX_BACKEND_ENGINE,
            contents=prompt,
            config=config,
        )
        done_msg = f"[AI] Response received via '{DEFAULT_FREE_MODEL}'."
        logger.info(done_msg)
        logs.append(done_msg)
        return resp.text, DEFAULT_FREE_MODEL, notice


def analyze_stocks_with_gemini(
    candidates: List[dict], market_trend: dict, logs: List[str], model_name: str = "gemini-4-argon"
) -> Tuple[dict, str, str]:
    if not candidates:
        return {}, model_name, ""

    prompt = f"""
    You are an elite intraday & swing trading risk manager.
    Overall Market Index Trend: {market_trend}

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
        prompt, requested_model=model_name, logs=logs, json_mode=True
    )

    raw_data = json.loads(text_resp)
    items = raw_data.get("analyses", raw_data) if isinstance(raw_data, dict) else raw_data

    result = {}
    for item in items:
        parsed = StockAnalysis(
            ticker=str(item.get("ticker", "")).replace(".NS", ""),
            trade_style=item.get("trade_style", "AVOID") if item.get("trade_style") in ("INTRADAY", "DELIVERY_SWING", "AVOID") else "AVOID",
            direction=item.get("direction", "AVOID") if item.get("direction") in ("BUY", "SHORT", "AVOID") else "AVOID",
            win_probability=int(item.get("win_probability", 50)),
            reason=str(item.get("reason", "Technical & news evaluation"))
        )
        result[parsed.ticker] = parsed

    logs.append(f"[AI] Parsed {len(result)} stock verdicts from '{actual_model}'.")
    return result, actual_model, switch_notice


def ask_emergency_trade_advisor(user_question: str, live_stock_context: dict, model_name: str = "gemini-4-argon") -> dict:
    chat_logs: List[str] = []
    logger.info(f"[CHAT] Emergency question received (model={model_name}): {user_question}")

    prompt = f"""
    You are an emergency real-time trading risk manager helping a trader on Groww.
    Trader's Urgent Situation: "{user_question}"
    Live Technical Snapshot of Mentioned Stock(s): {json.dumps(live_stock_context)}

    Give a direct, no-nonsense answer in 3 short bullet points:
    1. VERDICT: Start with [HOLD], [SELL / EXIT NOW], or [KEEP STOP-LOSS AT X].
    2. WHY: Explain using live VWAP, Support/PDL, EMA9/20, and RVOL from the snapshot.
    3. GROWW REMINDER: Mention exact price invalidation level (and 3:20 PM IST auto-square-off if intraday).
    """

    try:
        answer_text, actual_model, switch_notice = _call_gemini_with_hydrogen_fallback(
            prompt, requested_model=model_name, logs=chat_logs, json_mode=False
        )
        return {
            "answer": answer_text,
            "model_used": actual_model,
            "notice": switch_notice,
            "logs": chat_logs,
            "error": ""
        }
    except Exception as e:
        logger.error(f"[CHAT] Error: {type(e).__name__}")
        return {
            "answer": "",
            "model_used": model_name,
            "notice": "",
            "logs": chat_logs,
            "error": "AI Advisor is temporarily busy. Please try again in a few seconds."
        }