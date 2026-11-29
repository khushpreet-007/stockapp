import os
from typing import List, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

PROJECT_ID = os.getenv("PROJECT_ID", "your-gcp-project-id")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION
)

# --- DATA MODELS ---
class StockAnalysis(BaseModel):
    ticker: str
    verdict: Literal["TOP_PICK_BUY", "TOP_PICK_SHORT", "WATCHLIST", "TRAP_AVOID"]
    catalyst_type: str = Field(description="e.g., Earnings, Breakout, Sector News, Trap")
    bullets: List[str] = Field(description="2 short bullets explaining why")
    trade_plan: str = Field(description="Caveat or entry rule, e.g. Wait for 15-min high break")

class BatchAIResponse(BaseModel):
    analyses: List[StockAnalysis]

# --- GEMINI FUNCTION ---
def analyze_stocks_with_gemini(candidates: List[dict]) -> dict:
    if not candidates:
        return {}

    prompt = f"""
    You are an elite intraday trading desk analyst for Indian (NSE) and US markets.
    Review these top quantitative stock candidates (already filtered by RVOL, ATR%, and Gap%) along with their 24h headlines.
    
    Goal: Pick the 2-3 highest conviction intraday trades ('TOP_PICK_BUY' or 'TOP_PICK_SHORT').
    Rules:
    - If a stock has high RVOL + a genuine fresh news catalyst + reasonable gap (1% to 4%), mark TOP_PICK_BUY or TOP_PICK_SHORT.
    - If a stock gapped > 7% on hype or has no real catalyst, mark TRAP_AVOID (retail exhaustion risk).
    - Otherwise mark WATCHLIST.

    Candidates Data:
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