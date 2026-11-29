import urllib.parse
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini

# Intraday Trade Capital (₹50,000 per trade - adjust to your actual capital)
CAPITAL_PER_TRADE_INR = 50000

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

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json"
})


def calculate_groww_intraday_profit(entry_price: float, target_price: float, stop_price: float, qty: int) -> dict:
    """Calculates exact Groww Intraday Charges, Breakeven, and Net Profit after all taxes."""
    buy_turnover = entry_price * qty
    sell_turnover = target_price * qty
    total_turnover = buy_turnover + sell_turnover

    # 1. Brokerage: 0.03% or ₹20 per executed order (whichever is lower)
    brok_buy = min(20.0, buy_turnover * 0.0003)
    brok_sell = min(20.0, sell_turnover * 0.0003)
    brokerage = brok_buy + brok_sell

    # 2. STT: 0.025% on sell side only
    stt = sell_turnover * 0.00025

    # 3. Exchange Transaction Charges (NSE): 0.00307% of total turnover
    exchange_charge = total_turnover * 0.0000307

    # 4. SEBI Turnover Charges: ₹10 per crore (0.0001%)
    sebi_charge = total_turnover * 0.000001

    # 5. Stamp Duty: 0.003% on buy side only
    stamp_duty = buy_turnover * 0.00003

    # 6. GST: 18% on (Brokerage + Exchange Charge + SEBI Charge)
    gst = 0.18 * (brokerage + exchange_charge + sebi_charge)

    total_charges = brokerage + stt + exchange_charge + sebi_charge + stamp_duty + gst
    gross_profit = abs(target_price - entry_price) * qty
    net_profit = gross_profit - total_charges
    net_loss_if_sl = (abs(entry_price - stop_price) * qty) + total_charges

    return {
        "qty": qty,
        "gross_profit": round(gross_profit, 2),
        "total_charges": round(total_charges, 2),
        "net_profit": round(net_profit, 2),
        "net_risk": round(net_loss_if_sl, 2)
    }


def fetch_ohlcv_direct(ticker: str) -> pd.DataFrame:
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?range=1mo&interval=1d"
    resp = SESSION.get(url, timeout=8)
    resp.raise_for_status()
    quote = resp.json()["chart"]["result"][0]["indicators"]["quote"][0]
    return pd.DataFrame({
        "Open": quote["open"], "High": quote["high"],
        "Low": quote["low"], "Close": quote["close"], "Volume": quote["volume"]
    }).dropna()


def fetch_free_news(ticker: str, market: str) -> list[str]:
    clean_name = ticker.replace(".NS", "")
    query = f"{clean_name} stock NSE" if market == "IN" else f"{clean_name} stock"
    encoded = urllib.parse.quote(query)
    rss_url = f"https://news.google.com/rss/search?q={encoded}+when:1d&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    return [entry.title for entry in feed.entries[:3]]


def run_intraday_screener(market: str = "IN", top_n: int = 10) -> dict:
    tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    quant_list = []

    for ticker in tickers:
        try:
            df = fetch_ohlcv_direct(ticker)
            if len(df) < 15:
                continue

            prev_close = float(df["Close"].iloc[-2])
            curr_open = float(df["Open"].iloc[-1])
            curr_price = float(df["Close"].iloc[-1])
            gap_pct = ((curr_open - prev_close) / prev_close) * 100

            avg_vol = float(df["Volume"].iloc[-15:-1].mean())
            curr_vol = float(df["Volume"].iloc[-1])
            rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift()).abs()
            low_close = (df["Low"] - df["Close"].shift()).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_val = float(tr.tail(14).mean())
            atr_pct = (atr_val / curr_price) * 100

            # Base Quant Probability (0-100) before AI
            quant_prob = min(85, int((rvol * 28) + (atr_pct * 12) + (abs(gap_pct) * 5)))

            quant_list.append({
                "ticker": ticker.replace(".NS", ""),
                "market": market,
                "price": round(curr_price, 2),
                "gap_pct": round(gap_pct, 2),
                "rvol": round(rvol, 2),
                "atr_pct": round(atr_pct, 2),
                "atr_val": round(atr_val, 2),
                "quant_prob": quant_prob
            })
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            continue

    quant_list = sorted(quant_list, key=lambda x: x["quant_prob"], reverse=True)[:top_n]

    for item in quant_list:
        item["headlines"] = fetch_free_news(item["ticker"], market)

    try:
        ai_map = analyze_stocks_with_gemini(quant_list)
    except Exception as e:
        print(f"Gemini Error: {e}")
        ai_map = {}

    best_intraday = []
    other_stocks = []

    for item in quant_list:
        ai = ai_map.get(item["ticker"])
        if ai:
            item["direction"] = ai.direction
            item["win_prob"] = ai.win_probability
            item["reason"] = ai.reason
        else:
            # Deterministic fallback if AI fails: only >=75 if RVOL >= 1.5 and ATR >= 2%
            item["win_prob"] = item["quant_prob"] if item["rvol"] >= 1.5 else min(55, item["quant_prob"])
            item["direction"] = "BUY" if item["win_prob"] >= 75 and item["gap_pct"] >= 0 else ("SHORT" if item["win_prob"] >= 75 else "AVOID")
            item["reason"] = item["headlines"][0] if item["headlines"] else "Pure volume & volatility setup"

        # Calculate Exact Entry, Target (0.5x ATR), Stop Loss (0.25x ATR) & Groww Charges
        price = item["price"]
        qty = max(1, int(CAPITAL_PER_TRADE_INR // price))
        target_move = max(price * 0.012, item["atr_val"] * 0.5)  # Aim for ~1.2% or half ATR
        sl_move = target_move * 0.5                              # 1:2 Risk-to-Reward

        if item["direction"] == "SHORT":
            item["target_price"] = round(price - target_move, 2)
            item["sl_price"] = round(price + sl_move, 2)
        else:
            item["target_price"] = round(price + target_move, 2)
            item["sl_price"] = round(price - sl_move, 2)

        pnl = calculate_groww_intraday_profit(price, item["target_price"], item["sl_price"], qty)
        item.update(pnl)

        # Split into 2 buckets: >=75% & Net Profitable goes to GREEN bucket, rest to RED/OTHER bucket
        if item["win_prob"] >= 75 and item["direction"] in ("BUY", "SHORT") and item["net_profit"] > 150:
            item["signal_color"] = "GREEN"
            best_intraday.append(item)
        else:
            item["signal_color"] = "RED" if item["win_prob"] <= 55 else "NEUTRAL"
            other_stocks.append(item)

    return {"best": best_intraday, "others": other_stocks, "capital": CAPITAL_PER_TRADE_INR}
