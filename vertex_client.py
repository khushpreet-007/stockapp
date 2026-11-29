import os
from typing import List, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Automatically picks up your Cloud Run project (imageedit-498605)
PROJECT_ID = os.getenv("PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT") or "imageedit-498605"
LOCATION = os.getenv("GCP_LOCATION", "us-central1")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION
)

class StockAnalysis(BaseModel):
    ticker: str
    direction: Literal["BUY", "SHORT", "AVOID"]
    win_probability: int = Field(description="Win probability from 0 to 100. Give >=75 ONLY for A+ setups with strong RVOL > 1.3 and clear catalyst.")
    reason: str = Field(description="1 simple sentence in plain English explaining why to buy or avoid")

class BatchAIResponse(BaseModel):
    analyses: List[StockAnalysis]

def analyze_stocks_with_gemini(candidates: List[dict]) -> dict:
    if not candidates:
        return {}

    prompt = f"""
    You are a strict intraday risk manager. We only want 1 to 3 trades today that have a >= 75% probability of profit.
    If a stock has weak volume (RVOL < 1.2), conflicting news, or ~50% coin-flip odds, set direction='AVOID' and win_probability <= 50.
    Only give win_probability >= 75 if RVOL is strong AND news/momentum clearly supports a move.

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
