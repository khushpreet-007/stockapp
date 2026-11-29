import os
import json
from typing import List, Literal
from pydantic import BaseModel
from google import genai
from google.genai import types

PROJECT_ID = os.getenv("PROJECT_ID") 
LOCATION = os.getenv("GCP_LOCATION", "us-central1")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION
)

class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str

def analyze_stocks_with_gemini(candidates: List[dict], market_trend: dict, model_name: str = "gemini-4-argon") -> dict:
    if not candidates:
        return {}

    prompt = f"""
    You are an elite intraday & swing trading risk manager.
    Overall Market Index Trend: {market_trend}

    Each stock below already has exact Python-calculated technicals:
    - RVOL (ideal >= 1.5x / 2x+)
    - Price Momentum %
    - Above VWAP (True/False)
    - RSI 14 (50-70 is ideal bullish momentum; >75 is overbought)
    - EMA 9 > EMA 20 (True/False)
    - PDH Breakout (above Previous Day High) & PDL Breakdown
    - Support / Resistance levels & ATR%
    - Liquidity (Narrow Bid-Ask Spread check)
    - Recent News Headlines

    Rules:
    1. 'INTRADAY' (Same day): Needs strong RVOL (>=1.5x), Above VWAP (for BUY) or Below VWAP (for SHORT), EMA 9/20 alignment, and momentum/catalyst.
    2. 'DELIVERY_SWING' (Hold 2-3 days): MUST be direction='BUY' ONLY, EMA 9 > EMA 20, RSI between 50-70, and positive catalyst capable of a 3.5%+ move.
    3. 'AVOID': Anything with ~50% coin-flip odds, weak volume, or overextended traps.
    4. STRICT RULE: Only assign win_probability >= 75 to A+ high-conviction trades. Give <= 50 to average/choppy setups.
    5. Keep 'reason' to 1 short plain-English sentence explaining the setup.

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

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    raw_data = json.loads(response.text)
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

    return result