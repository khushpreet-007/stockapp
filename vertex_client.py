import os
from typing import List, Literal
from pydantic import BaseModel, Field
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
    trade_style: Literal["INTRADAY", "DELIVERY_SWING", "AVOID"] = Field(
        description="INTRADAY for high RVOL same-day momentum; DELIVERY_SWING for 2-3 day uptrend + strong news; AVOID if weak/choppy."
    )
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int = Field(description="0 to 100. Give >=75 ONLY for high-conviction setups.")
    reason: str = Field(description="1 short plain-English sentence explaining why")

class BatchAIResponse(BaseModel):
    analyses: List[StockAnalysis]

def analyze_stocks_with_gemini(candidates: List[dict]) -> dict:
    if not candidates:
        return {}

    prompt = f"""
    You are a strict Indian & US stock trading risk manager. Categorize each stock into ONE of three buckets:
    1. 'INTRADAY' (Same day): Needs strong today's RVOL (>=1.3x) and intraday momentum/news. Can be BUY or SHORT.
    2. 'DELIVERY_SWING' (Hold 2-3 days): MUST be direction='BUY' ONLY, price above 5-day & 10-day SMA (uptrend), with multi-day positive news/earnings catalyst capable of a 3%-5% move.
    3. 'AVOID': Anything with ~50% coin-flip odds, low volume, or risky hype traps.

    Strict Rule: Only give win_probability >= 75 if conviction is genuinely high. For 50/50 setups, give <= 50.

    Candidates:
    {candidates}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchAIResponse,
            temperature=0.1,
        ),
    )

    parsed = BatchAIResponse.model_validate_json(response.text)
    return {item.ticker: item for item in parsed.analyses}
