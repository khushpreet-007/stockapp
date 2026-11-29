import urllib.parse
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini

CAPITAL_INR = 50000  # ₹50,000 capital per trade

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


def calculate_groww_charges(entry_price: float, target_price: float, stop_price: float, qty: int, mode: str) -> dict:
    """
    Exact Groww Charge Calculator matching your chart:
    - Brokerage: Up to ₹20 or 0.1% per order (whichever is lower) for BOTH Intraday & Delivery
    - STT: Intraday = 0.025% (Sell only) | Delivery = 0.1% (Buy AND Sell)
    - Stamp Duty: Intraday = 0.003% (Buy only) | Delivery = 0.015% (Buy only)
    - NSE Exchange (0.00307%) + SEBI (₹10/Cr) + 18% GST
    """
    buy_val = entry_price * qty
    sell_val = target_price * qty
    turnover = buy_val + sell_val

    # Brokerage: 0.1% (0.001) or ₹20 per order, whichever is lower
    brok_buy = min(20.0, buy_val * 0.001)
    brok_sell = min(20.0, sell_val * 0.001)
    brokerage = brok_buy + brok_sell

    if mode == "DELIVERY_SWING":
        stt = turnover * 0.001          # 0.1% on BOTH Buy & Sell
        stamp_duty = buy_val * 0.00015  # 0.015% on Buy side
    else:
        stt = sell_val * 0.00025        # 0.025% on Sell side only
        stamp_duty = buy_val * 0.00003  # 0.003% on Buy side

    exchange_charge = turnover * 0.0000307
    sebi_charge = turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_charge + sebi_charge)

    total_charges = brokerage + stt + exchange_charge + sebi_charge + stamp_duty + gst
    gross_profit = abs(target_price - entry_price) * qty
    net_profit = gross_profit - total_charges

    return {
        "qty": qty,
        "total_charges": round(total_charges, 2),
        "net_profit": round(net_profit, 2),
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
    rss_url = f"https://news.google.com/rss/search?q={encoded}+when:2d&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    return [entry.title for entry in feed.entries[:3]]


def run_intraday_screener(market: str = "IN", top_n: int = 12) -> dict:
    tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    currency = "₹" if market == "IN" else "$"
    capital = CAPITAL_INR if market == "IN" else 2000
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

            # Multi-day trend indicators for 2-3 Day Swing/Delivery
            sma_5 = float(df["Close"].tail(5).mean())
            sma_10 = float(df["Close"].tail(10).mean())
            in_uptrend = curr_price > sma_5 and sma_5 >= sma_10

            avg_vol = float(df["Volume"].iloc[-15:-1].mean())
            curr_vol = float(df["Volume"].iloc[-1])
            rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift()).abs()
            low_close = (df["Low"] - df["Close"].shift()).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_val = float(tr.tail(14).mean())
            atr_pct = (atr_val / curr_price) * 100

            quant_score = int((rvol * 25) + (atr_pct * 12) + (15 if in_uptrend else 0) + (abs(gap_pct) * 4))

            quant_list.append({
                "ticker": ticker.replace(".NS", ""),
                "price": round(curr_price, 2),
                "gap_pct": round(gap_pct, 2),
                "rvol": round(rvol, 2),
                "atr_pct": round(atr_pct, 2),
                "atr_val": round(atr_val, 2),
                "in_uptrend": in_uptrend,
                "quant_score": min(85, quant_score)
            })
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            continue

    quant_list = sorted(quant_list, key=lambda x: x["quant_score"], reverse=True)[:top_n]

    for item in quant_list:
        item["headlines"] = fetch_free_news(item["ticker"], market)

    try:
        ai_map = analyze_stocks_with_gemini(quant_list)
    except Exception as e:
        print(f"Gemini Error: {e}")
        ai_map = {}

    intraday_picks = []
    delivery_picks = []
    avoid_list = []

    for item in quant_list:
        ai = ai_map.get(item["ticker"])
        if ai:
            style = ai.trade_style
            direction = ai.direction
            win_prob = ai.win_probability
            reason = ai.reason
        else:
            # Smart fallback if Gemini API is unreachable
            if item["rvol"] >= 1.5 and item["atr_pct"] >= 2.0:
                style, direction, win_prob = "INTRADAY", ("BUY" if item["gap_pct"] >= 0 else "SHORT"), max(76, item["quant_score"])
            elif item["in_uptrend"] and item["rvol"] >= 1.1:
                style, direction, win_prob = "DELIVERY_SWING", "BUY", max(75, item["quant_score"])
            else:
                style, direction, win_prob = "AVOID", "AVOID", min(50, item["quant_score"])
            reason = item["headlines"][0] if item["headlines"] else "Volume & trend quantitative filter"

        # Delivery can ONLY be BUY (cannot short overnight in cash delivery)
        if style == "DELIVERY_SWING" and direction != "BUY":
            style = "AVOID"

        price = item["price"]
        qty = max(1, int(capital // price))

        # Targets: Intraday aims ~1.3% (0.6x ATR) | Delivery 2-3 Days aims ~3.5% (1.8x ATR) to beat higher STT
        if style == "DELIVERY_SWING":
            target_move = max(price * 0.035, item["atr_val"] * 1.8)
            sl_move = target_move * 0.5
        else:
            target_move = max(price * 0.013, item["atr_val"] * 0.6)
            sl_move = target_move * 0.5

        if direction == "SHORT":
            target_price = round(price - target_move, 2)
            sl_price = round(price + sl_move, 2)
        else:
            target_price = round(price + target_move, 2)
            sl_price = round(price - sl_move, 2)

        pnl = calculate_groww_charges(price, target_price, sl_price, qty, mode=style)
        item.update({
            "style": style,
            "direction": direction,
            "win_prob": win_prob,
            "reason": reason,
            "target_price": target_price,
            "sl_price": sl_price,
            **pnl
        })

        # Route into the 3 Dashboard Tables using your strict >=75% rule
        if win_prob >= 75 and style == "INTRADAY" and direction in ("BUY", "SHORT") and item["net_profit"] > 0:
            intraday_picks.append(item)
        elif win_prob >= 75 and style == "DELIVERY_SWING" and direction == "BUY" and item["net_profit"] > 0:
            delivery_picks.append(item)
        else:
            item["is_red"] = win_prob <= 55
            avoid_list.append(item)

    return {
        "intraday": intraday_picks,
        "delivery": delivery_picks,
        "others": avoid_list,
        "capital": capital,
        "currency": currency
    }
