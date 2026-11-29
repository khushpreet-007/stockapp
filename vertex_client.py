import os
import json
from typing import List, Literal, Tuple
from pydantic import BaseModel
from google import genai
from google.genai import types

# Reads strictly from environment variables - no hardcoded project IDs
PROJECT_ID = os.getenv("PROJECT_ID") 
LOCATION = os.getenv("GCP_LOCATION", "global")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION
)

DEFAULT_FREE_MODEL = "gemini-4-hydrogen"


class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str


def _call_gemini_with_hydrogen_fallback(prompt: str, requested_model: str, json_mode: bool = True) -> Tuple[str, str, str]:
    """
    Calls requested Gemini 4 model.
    If it fails, switches strictly to default free model 'gemini-4-hydrogen' and returns a notice.
    Never exposes raw GCP project IDs or URLs.
    """
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else "text/plain",
        temperature=0.1,
    )

    try:
        resp = client.models.generate_content(
            model=requested_model,
            contents=prompt,
            config=config,
        )
        return resp.text, requested_model, ""
    except Exception:
        # If requested model fails, switch to lower free model gemini-4-hydrogen
        if requested_model.lower() != DEFAULT_FREE_MODEL:
            try:
                resp = client.models.generate_content(
                    model=DEFAULT_FREE_MODEL,
                    contents=prompt,
                    config=config,
                )
                notice = (
                    f"Model '{requested_model}' did not return a response. "
                    f"Switched to lower default model '{DEFAULT_FREE_MODEL}'."
                )
                return resp.text, DEFAULT_FREE_MODEL, notice
            except Exception:
                raise RuntimeError(
                    f"Neither '{requested_model}' nor lower default model '{DEFAULT_FREE_MODEL}' returned a response right now. Please wait and try again."
                )
        else:
            raise RuntimeError(
                f"Default model '{DEFAULT_FREE_MODEL}' did not return a response right now. Please wait and try again."
            )


def analyze_stocks_with_gemini(
    candidates: List[dict], market_trend: dict, model_name: str = "gemini-4-argon"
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
        prompt, requested_model=model_name, json_mode=True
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

    return result, actual_model, switch_notice


def ask_emergency_trade_advisor(user_question: str, live_stock_context: dict, model_name: str = "gemini-4-argon") -> dict:
    """Handles urgent mid-trade questions (e.g. 'Stock is dipping, hold or sell?')."""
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
            prompt, requested_model=model_name, json_mode=False
        )
        return {
            "answer": answer_text,
            "model_used": actual_model,
            "notice": switch_notice,
            "error": ""
        }
    except Exception as err:
        return {
            "answer": "",
            "model_used": model_name,
            "notice": "",
            "error": str(err)
        }