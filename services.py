import urllib.parse
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini

WATCHLIST = {
    "IN": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "SBIN.NS", "TATAMOTORS.NS", "BAJFINANCE.NS", "LT.NS", "AXISBANK.NS",
        "SUNPHARMA.NS", "MARUTI.NS", "ZOMATO.NS", "TRENT.NS", "HAL.NS"
    ],
    "US": [
        "NVDA", "META", "GOOGL", "AAPL", "MSFT",
        "AMZN", "TSLA", "AMD", "NFLX", "PLTR"
    ]
}

# Persistent session with real browser headers to bypass Cloud Run IP blocks
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json"
})

def fetch_ohlcv_direct(ticker: str) -> pd.DataFrame:
    """Fetches 1-month daily OHLCV directly from Yahoo v8 Chart API (Cloud Run safe)."""
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?range=1mo&interval=1d"
    resp = SESSION.get(url, timeout=8)
    resp.raise_for_status()
    data = resp.json()
    
    result = data["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Open": quote["open"],
        "High": quote["high"],
        "Low": quote["low"],
        "Close": quote["close"],
        "Volume": quote["volume"]
    })
    return df.dropna()

def fetch_free_news(ticker: str, market: str) -> list[str]:
    clean_name = ticker.replace(".NS", "")
    query = f"{clean_name} stock NSE" if market == "IN" else f"{clean_name} stock"
    encoded = urllib.parse.quote(query)
    rss_url = f"https://news.google.com/rss/search?q={encoded}+when:1d&hl=en-IN&gl=IN&ceid=IN:en"
    
    feed = feedparser.parse(rss_url)
    return [entry.title for entry in feed.entries[:4]]

def run_intraday_screener(market: str = "IN", top_n: int = 8) -> list[dict]:
    tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    quant_list = []

    for ticker in tickers:
        try:
            df = fetch_ohlcv_direct(ticker)
            if len(df) < 15:
                continue

            # Math: Price & Gap %
            prev_close = float(df["Close"].iloc[-2])
            curr_open = float(df["Open"].iloc[-1])
            curr_price = float(df["Close"].iloc[-1])
            gap_pct = ((curr_open - prev_close) / prev_close) * 100

            # Math: RVOL (Today's Volume vs 14-day Avg Volume)
            avg_vol = float(df["Volume"].iloc[-15:-1].mean())
            curr_vol = float(df["Volume"].iloc[-1])
            rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

            # Math: 14-Day ATR %
            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift()).abs()
            low_close = (df["Low"] - df["Close"].shift()).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_pct = (float(tr.tail(14).mean()) / curr_price) * 100

            # Rank Score: Prioritize high RVOL + high ATR% + Gap
            score = (rvol * 0.45) + (atr_pct * 0.35) + (abs(gap_pct) * 0.20)

            quant_list.append({
                "ticker": ticker.replace(".NS", ""),
                "market": market,
                "price": round(curr_price, 2),
                "gap_pct": round(gap_pct, 2),
                "rvol": round(rvol, 2),
                "atr_pct": round(atr_pct, 2),
                "score": round(score, 2)
            })
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            continue

    # 2. Sort & Filter Top N in Python
    quant_list = sorted(quant_list, key=lambda x: x["score"], reverse=True)[:top_n]

    # 3. Fetch headlines ONLY for the top filtered stocks
    for item in quant_list:
        item["headlines"] = fetch_free_news(item["ticker"], market)

    # 4. Call Gemini Vertex AI
    try:
        ai_map = analyze_stocks_with_gemini(quant_list)
    except Exception as e:
        print(f"Gemini Error: {e}")
        ai_map = {}

    # 5. Merge Quant + AI results
    for item in quant_list:
        ai = ai_map.get(item["ticker"])
        if ai:
            item["verdict"] = ai.verdict
            item["catalyst_type"] = ai.catalyst_type
            item["bullets"] = ai.bullets
            item["trade_plan"] = ai.trade_plan
        else:
            item["verdict"] = "WATCHLIST"
            item["catalyst_type"] = "Quant Setup"
            item["bullets"] = item["headlines"][:2] if item["headlines"] else ["No recent news"]
            item["trade_plan"] = "Trade pure price action / VWAP"

    return quant_list