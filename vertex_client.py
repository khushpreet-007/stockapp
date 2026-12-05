"""
Gemini/Vertex AI integration for the stock screener.

The model returns a setup ranking score, not a statistically calibrated
probability of profit. Historical backtesting is required before any
score can be interpreted as a probability.
"""
import json
import logging
import os
import re
import urllib.request
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from google import genai
from google.genai import types

logger = logging.getLogger("stockapp")

GEMINI_4_MODELS: Dict[str, Tuple[str, ...]] = {
    "gemini-4-carbon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-neon": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
    "gemini-4-argon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-hydrogen": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
}
DEFAULT_FREE_MODEL = "gemini-4-hydrogen"


def _get_gcp_project_id() -> str:
    for env_name in ("PROJECT_ID", "GOOGLE_CLOUD_PROJECT"):
        project = os.getenv(env_name, "").strip()
        if project:
            return project
    try:
        request = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.read().decode("utf-8").strip()
    except Exception:
        return ""


PROJECT_ID = _get_gcp_project_id()
LOCATION = os.getenv("GCP_LOCATION", "global").strip() or "global"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def _create_vertex_client() -> genai.Client:
    if not PROJECT_ID:
        raise RuntimeError(
            "Google Cloud project is not configured. Set PROJECT_ID or GOOGLE_CLOUD_PROJECT."
        )
    base_url = (
        "https://aiplatform.googleapis.com"
        if LOCATION == "global"
        else f"https://{LOCATION}-aiplatform.googleapis.com"
    )
    return genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        http_options=types.HttpOptions(base_url=base_url, timeout=35000),
    )


client = _create_vertex_client()
api_key_client: Optional[genai.Client] = (
    genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=35000))
    if GEMINI_API_KEY else None
)


class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    setup_score: int = Field(default=50, ge=0, le=95)
    reason: str = "Technical evaluation"

    # Backward-compatible field for older service/frontend versions.
    @property
    def win_probability(self) -> int:
        return self.setup_score


def _build_config(
    model_name: str,
    thinking_level: str = "LOW",
    json_mode: bool = True,
) -> types.GenerateContentConfig:
    valid_levels = GEMINI_4_MODELS.get(model_name.lower().strip(), ("LOW", "MEDIUM", "HIGH"))
    level = thinking_level.upper()
    if level not in valid_levels:
        level = "LOW"
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level),
        max_output_tokens=8192,
        temperature=0.1,
        response_mime_type="application/json" if json_mode else "text/plain",
    )


def _safe_parse_json_list(text_resp: str) -> List[dict]:
    """Parse complete JSON, with a brace-aware fallback for truncated responses."""
    cleaned = (text_resp or "").strip()
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            rows = parsed.get("analyses", [])
            return rows if isinstance(rows, list) else []
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        pass

    # Extract complete top-level objects without breaking on braces inside strings.
    objects: List[dict] = []
    depth = 0
    start = None
    in_string = False
    escaped = False
    for index, char in enumerate(cleaned):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        obj = json.loads(cleaned[start:index + 1])
                        if isinstance(obj, dict) and "ticker" in obj:
                            objects.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start = None
    return objects


def _generate_single_model(
    model_name: str,
    prompt: str,
    config: types.GenerateContentConfig,
    logs: List[str],
) -> str:
    try:
        response = client.models.generate_content(
            model=model_name, contents=prompt, config=config
        )
        if not response.text:
            raise RuntimeError(f"Empty response from Vertex AI model {model_name}.")
        return response.text
    except Exception as vertex_error:
        if api_key_client is None:
            raise
        logs.append(
            f"[AI] Vertex request failed ({type(vertex_error).__name__}); retrying with API key."
        )
        response = api_key_client.models.generate_content(
            model=model_name, contents=prompt, config=config
        )
        if not response.text:
            raise RuntimeError(f"Empty response from API-key model {model_name}.")
        return response.text


def _call_gemini_with_hydrogen_fallback(
    prompt: str,
    requested_model: str,
    logs: List[str],
    thinking_level: str = "LOW",
    json_mode: bool = True,
) -> Tuple[str, str, str]:
    requested = (requested_model or "gemini-4-argon").strip().lower()
    if requested not in GEMINI_4_MODELS:
        requested = "gemini-4-argon"

    logs.append(f"[AI] Requesting {requested} (thinking={thinking_level}).")
    try:
        response_text = _generate_single_model(
            requested, prompt, _build_config(requested, thinking_level, json_mode), logs
        )
        logs.append(f"[AI] {requested} responded.")
        return response_text, requested, ""
    except Exception as primary_error:
        logs.append(f"[AI] {requested} failed: {type(primary_error).__name__}.")

    if requested == DEFAULT_FREE_MODEL:
        raise RuntimeError(f"Model {requested} did not respond.")

    fallback_config = _build_config(DEFAULT_FREE_MODEL, "LOW", json_mode)
    try:
        response_text = _generate_single_model(
            DEFAULT_FREE_MODEL, prompt, fallback_config, logs
        )
        notice = f"{requested} failed; response generated with {DEFAULT_FREE_MODEL}."
        logs.append(f"[AI] Fallback {DEFAULT_FREE_MODEL} responded.")
        return response_text, DEFAULT_FREE_MODEL, notice
    except Exception as fallback_error:
        logs.append(f"[AI] Fallback failed: {type(fallback_error).__name__}.")
        raise RuntimeError(
            f"Both {requested} and {DEFAULT_FREE_MODEL} failed."
        ) from fallback_error


def _normalise_analysis(item: dict) -> Optional[StockAnalysis]:
    ticker = str(item.get("ticker") or "").replace(".NS", "").strip().upper()
    if not ticker:
        return None

    style = str(item.get("trade_style", "AVOID")).upper()
    direction = str(item.get("direction", "AVOID")).upper()
    if style not in ("INTRADAY", "DELIVERY_SWING", "AVOID"):
        style = "AVOID"
    if direction not in ("BUY", "SHORT", "AVOID"):
        direction = "AVOID"

    raw_score = item.get("setup_score", item.get("win_probability", 50))
    try:
        score = max(0, min(95, int(float(raw_score))))
    except (TypeError, ValueError):
        score = 50

    reason = re.sub(r"\s+", " ", str(item.get("reason") or "Technical evaluation")).strip()
    return StockAnalysis(
        ticker=ticker,
        trade_style=style,
        direction=direction,
        setup_score=score,
        reason=reason[:220],
    )


def analyze_stocks_with_gemini(
    candidates: List[dict],
    market_trend: dict,
    logs: List[str],
    model_name: str = "gemini-4-argon",
) -> Tuple[Dict[str, StockAnalysis], str, str]:
    if not candidates:
        return {}, model_name, ""

    compact = []
    for candidate in candidates:
        compact.append({
            "ticker": candidate.get("ticker"),
            "price": candidate.get("price"),
            "rvol": candidate.get("rvol"),
            "momentum_pct": candidate.get("momentum_pct"),
            "day_change_pct": candidate.get("day_change_pct"),
            "above_vwap": candidate.get("above_vwap"),
            "intraday_verified": candidate.get("intraday_verified", False),
            "rsi_14": candidate.get("rsi_14"),
            "ema_bullish": candidate.get("ema_bullish"),
            "pdh_breakout": candidate.get("pdh_breakout"),
            "pdl_breakdown": candidate.get("pdl_breakdown"),
            "atr_pct": candidate.get("atr_pct"),
            "liquidity_ok": candidate.get("liquidity_ok"),
            "is_overextended": candidate.get("is_overextended"),
            "quant_score": candidate.get("quant_score"),
            "headlines": candidate.get("headlines", [])[:3],
        })

    prompt = (
        "You are a conservative technical stock screener. Rank the supplied candidates; "
        "do not invent missing market data.\n"
        f"Market index context: {json.dumps(market_trend)}\n\n"
        "Important definitions:\n"
        "- setup_score is a technical setup ranking from 0 to 95, NOT a probability of profit.\n"
        "- News is optional context and must never be mandatory. Lack of headlines is not a reason to reject a technically sound setup.\n"
        "- Intraday BUY requires verified current-session 5-minute data, price above VWAP, positive short-term structure, and preferably EMA alignment.\n"
        "- Intraday SHORT requires verified current-session 5-minute data, price below VWAP, negative short-term structure, and preferably bearish EMA alignment.\n"
        "- If intraday_verified is false, do NOT recommend INTRADAY. You may classify it as DELIVERY_SWING or AVOID.\n"
        "- Delivery swing is BUY-only; prefer bullish EMA alignment, RSI roughly 45-72, and room before resistance.\n"
        "- Consider neutral market conditions neutral; do not force a bearish decision.\n"
        "- Give strong but imperfect setups a 60-74 score so the application can show them as watchlist candidates.\n"
        "- Scores 75+ should be reserved for strong confluence, not merely because a candidate must be selected.\n"
        "- Return AVOID when the technical picture is poor or the data is unreliable.\n"
        "- Keep reason concise (maximum 18 words).\n\n"
        "Return only JSON in this schema:\n"
        '{"analyses":[{"ticker":"RELIANCE","trade_style":"INTRADAY",'
        '"direction":"BUY","setup_score":78,"reason":"Above VWAP with volume expansion and a confirmed breakout."}]}\n\n'
        f"Candidates:\n{json.dumps(compact)}"
    )

    response_text, actual_model, notice = _call_gemini_with_hydrogen_fallback(
        prompt=prompt,
        requested_model=model_name,
        logs=logs,
        thinking_level="LOW",
        json_mode=True,
    )

    parsed_rows = _safe_parse_json_list(response_text)
    results: Dict[str, StockAnalysis] = {}
    for row in parsed_rows:
        if not isinstance(row, dict):
            continue
        parsed = _normalise_analysis(row)
        if parsed:
            results[parsed.ticker] = parsed

    logs.append(f"[AI] Parsed {len(results)} stock assessments from {actual_model}.")
    return results, actual_model, notice


def ask_emergency_trade_advisor(
    user_question: str,
    live_stock_context: dict,
    model_name: str = "gemini-4-argon",
) -> dict:
    logs: List[str] = []
    prompt = (
        "You are a cautious trading risk assistant. Do not claim certainty or invent live prices.\n"
        f"Trader question: {user_question}\n"
        f"Available technical snapshot: {json.dumps(live_stock_context)}\n\n"
        "Respond in three short bullet points:\n"
        "1. VERDICT: explain whether the available snapshot supports holding, reducing, exiting, or waiting.\n"
        "2. WHY: cite only values actually present in the snapshot (VWAP, support/PDL, EMA9/20, RVOL).\n"
        "3. RISK: state the invalidation level only if it can be derived from supplied data; remind the user that gaps/slippage can exceed a stop.\n"
        "If no verified current-session data exists, say so and do not give a live intraday call."
    )

    try:
        answer, actual_model, notice = _call_gemini_with_hydrogen_fallback(
            prompt=prompt,
            requested_model=model_name,
            logs=logs,
            thinking_level="LOW",
            json_mode=False,
        )
        return {
            "answer": answer,
            "model_used": actual_model,
            "notice": notice,
            "logs": logs,
            "error": "",
        }
    except Exception as exc:
        logger.exception("[CHAT] Emergency advisor failed")
        return {
            "answer": "",
            "model_used": model_name,
            "notice": "",
            "logs": logs,
            "error": f"AI Advisor unavailable ({type(exc).__name__}). Please try again.",
        }
