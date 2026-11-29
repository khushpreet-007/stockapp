import os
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

# --- PYDANTIC MODELS FOR PYTHON ---
class StockAnalysis(BaseModel):
    ticker: str
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"]
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int
    reason: str

class BatchAIResponse(BaseModel):
    analyses: List[StockAnalysis]

# --- FLAT GEMINI SCHEMA (No $defs / $ref error) ---
GEMINI_RESPONSE_SCHEMA = types.Schema(
    type="OBJECT",
    properties={
        "analyses": types.Schema(
            type="ARRAY",
            items=types.Schema(
                type="OBJECT",
                properties={
                    "ticker": types.Schema(type="STRING"),
                    "trade_style": types.Schema(
                        type="STRING",
                        enum=["INTRADAY", "DELIVERY_SWING", "AVOID"],
                    ),
                    "direction": types.Schema(
                        type="STRING",
                        enum=["BUY", "SHORT", "AVOID"],
                    ),
                    "win_probability": types.Schema(type="INTEGER"),
                    "reason": types.Schema(type="STRING"),
                },
                required=["ticker", "trade_style", "direction", "win_probability", "reason"],
            ),
        )
    },
    required=["analyses"],
)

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

    Candidates Data:
    {candidates}
    """

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GEMINI_RESPONSE_SCHEMA,
            temperature=0.1,
        ),
    )

    parsed = BatchAIResponse.model_validate_json(response.text)
    return {item.ticker: item for item in parsed.analyses}
