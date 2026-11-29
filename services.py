import urllib.parse
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini

CAPITAL_INR = 50000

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


def calculate_groww_charges(entry_price: float, target_price: float, qty: int, mode: str) -> dict:
    buy_val = entry_price * qty
    sell_val = target_price * qty
    turnover = buy_val + sell_val

    brok_buy = min(20.0, buy_val * 0.001)
    brok_sell = min(20.0, sell_val * 0.001)
    brokerage = brok_buy + brok_sell

    if mode == "DELIVERY_SWING":
        stt = turnover * 0.001          # 0.1% Buy & Sell
        stamp_duty = buy_val * 0.00015  # 0.015% Buy
    else:
        stt = sell_val * 0.00025        # 0.025% Sell only
        stamp_duty = buy_val * 0.00003  # 0.003% Buy

    exchange_charge = turnover * 0.0000307
    sebi_charge = turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_charge + sebi_charge)

    total_charges = brokerage + stt + exchange_charge + sebi_charge + stamp_duty + gst
    gross_profit = abs(target_price - entry_price) * qty
    return {
        "qty": qty,
        "total_charges": round(total_charges, 2),
        "net_profit": round(gross_profit - total_charges, 2),
    }


def fetch_ohlcv_direct(ticker: str) -> pd.DataFrame:
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?range=2mo&interval=1d"
    resp = SESSION.get(url, timeout=8)
    resp.raise_for_status()
    quote = resp.json()["chart"]["result"][0]["indicators"]["quote"][0]
    return pd.DataFrame({
        "Open": quote["open"], "High": quote["high"],
        "Low": quote["low"], "Close": quote["close"], "Volume": quote["volume"]
    }).dropna()


def fetch_market_trend(market: str) -> dict:
    """Checks broad Market Index Trend: Nifty 50 (^NSEI) or Nasdaq (^IXIC)."""
    idx_ticker = "^NSEI" if market == "IN" else "^IXIC"
    idx_name = "NIFTY 50" if market == "IN" else "NASDAQ"
    try:
        df = fetch_ohlcv_direct(idx_ticker)
        curr = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2])
        ema9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
        chg_pct = ((curr - prev) / prev) * 100
        trend = "BULLISH" if (curr > ema9 and chg_pct >= -0.2) else "BEARISH"
        return {"index": idx_name, "trend": trend, "change_pct": round(chg_pct, 2), "level": round(curr, 2)}
    except Exception:
        return {"index": idx_name, "trend": "NEUTRAL", "change_pct": 0.0, "level": 0.0}


def fetch_free_news(ticker: str, market: str) -> list[str]:
    clean_name = ticker.replace(".NS", "")
    query = f"{clean_name} stock NSE" if market == "IN" else f"{clean_name} stock"
    encoded = urllib.parse.quote(query)
    rss_url = f"https://news.google.com/rss/search?q={encoded}+when:2d&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    return [entry.title for entry in feed.entries[:3]]


def compute_rsi_14(series: pd.Series) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    last_loss = float(loss.iloc[-1])
    if last_loss == 0:
        return 100.0
    rs = float(gain.iloc[-1]) / last_loss
    return round(100 - (100 / (1 + rs)), 1)


def run_intraday_screener(market: str = "IN", model_name: str = "gemini-4-argon", top_n: int = 12) -> dict:
    tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    currency = "₹" if market == "IN" else "$"
    capital = CAPITAL_INR if market == "IN" else 2000

    # 1. Broad Market Trend (Nifty / Nasdaq)
    market_trend = fetch_market_trend(market)
    quant_list = []

    for ticker in tickers:
        try:
            df = fetch_ohlcv_direct(ticker)
            if len(df) < 22:
                continue

            curr_open = float(df["Open"].iloc[-1])
            curr_price = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])

            # 2. Previous Day High (PDH) & Low (PDL)
            pdh = float(df["High"].iloc[-2])
            pdl = float(df["Low"].iloc[-2])
            pdh_breakout = curr_price > pdh
            pdl_breakdown = curr_price < pdl

            # 3. Price Momentum (Intraday candle strength + gap)
            momentum_pct = ((curr_price - curr_open) / curr_open) * 100

            # 4. Relative Volume (RVOL)
            avg_vol = float(df["Volume"].iloc[-15:-1].mean())
            curr_vol = float(df["Volume"].iloc[-1])
            rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

            # 5. VWAP (5-day anchored volume-weighted average price)
            typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
            vol_5d = df["Volume"].tail(5).sum()
            vwap = float((typical_price * df["Volume"]).tail(5).sum() / vol_5d) if vol_5d > 0 else curr_price
            above_vwap = curr_price > vwap

            # 6. RSI (14) — 50 to 70 is ideal bullish momentum
            rsi_14 = compute_rsi_14(df["Close"])

            # 7. EMA 9 & EMA 20
            ema_9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
            ema_20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
            ema_bullish = ema_9 > ema_20

            # 8. Support & Resistance (10-day Swing Low / Swing High)
            support = float(df["Low"].iloc[-11:-1].min())
            resistance = float(df["High"].iloc[-11:-1].max())

            # 9. ATR (14) Volatility
            tr = pd.concat([
                df["High"] - df["Low"],
                (df["High"] - df["Close"].shift()).abs(),
                (df["Low"] - df["Close"].shift()).abs()
            ], axis=1).max(axis=1)
            atr_val = float(tr.tail(14).mean())
            atr_pct = (atr_val / curr_price) * 100

            # 10. Bid-Ask Spread Proxy (High Turnover = Narrow Spread)
            turnover_cr = (curr_price * curr_vol) / 1e7 if market == "IN" else (curr_price * curr_vol) / 1e6
            spread_quality = "NARROW" if turnover_cr >= 25 else "WIDE"

            # Composite Quantitative Score (0 - 100) using all parameters
            score = 0
            if rvol >= 2.0: score += 25
            elif rvol >= 1.5: score += 18
            elif rvol >= 1.1: score += 8

            if above_vwap: score += 15
            if ema_bullish: score += 15
            if 50 <= rsi_14 <= 70: score += 15
            if pdh_breakout: score += 12
            if momentum_pct > 0.3: score += 8
            if atr_pct >= 1.8: score += 5
            if spread_quality == "NARROW": score += 5

            quant_list.append({
                "ticker": ticker.replace(".NS", ""),
                "price": round(curr_price, 2),
                "rvol": round(rvol, 2),
                "momentum_pct": round(momentum_pct, 2),
                "vwap": round(vwap, 2),
                "above_vwap": above_vwap,
                "rsi_14": rsi_14,
                "ema_9": round(ema_9, 2),
                "ema_20": round(ema_20, 2),
                "ema_bullish": ema_bullish,
                "pdh": round(pdh, 2),
                "pdl": round(pdl, 2),
                "pdh_breakout": pdh_breakout,
                "pdl_breakdown": pdl_breakdown,
                "support": round(support, 2),
                "resistance": round(resistance, 2),
                "atr_val": round(atr_val, 2),
                "atr_pct": round(atr_pct, 2),
                "spread_quality": spread_quality,
                "quant_score": min(95, score)
            })
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            continue

    # Sort by our 12-parameter quant score and take Top N
    quant_list = sorted(quant_list, key=lambda x: x["quant_score"], reverse=True)[:top_n]

    # 11. Fetch News/Catalysts only for top candidates
    for item in quant_list:
        item["headlines"] = fetch_free_news(item["ticker"], market)

    # 12. Call Selected Gemini 4 Model
    ai_error = None
    try:
        ai_map = analyze_stocks_with_gemini(quant_list, market_trend, model_name=model_name)
    except Exception as e:
        ai_error = str(e)
        print(f"Gemini ({model_name}) Error: {e}")
        ai_map = {}

    intraday_picks, delivery_picks, avoid_list = [], [], []

    for item in quant_list:
        ai = ai_map.get(item["ticker"])
        if ai:
            style, direction, win_prob, reason = ai.trade_style, ai.direction, ai.win_probability, ai.reason
        else:
            # Pure Quantitative Fallback if Gemini fails
            if item["quant_score"] >= 75 and item["rvol"] >= 1.5:
                style, direction, win_prob = "INTRADAY", ("BUY" if item["above_vwap"] else "SHORT"), item["quant_score"]
            elif item["quant_score"] >= 75 and item["ema_bullish"] and 50 <= item["rsi_14"] <= 70:
                style, direction, win_prob = "DELIVERY_SWING", "BUY", item["quant_score"]
            else:
                style, direction, win_prob = "AVOID", "AVOID", min(55, item["quant_score"])
            reason = item["headlines"][0] if item["headlines"] else "Quantitative technical score"

        if style == "DELIVERY_SWING" and direction != "BUY":
            style = "AVOID"

        price = item["price"]
        qty = max(1, int(capital // price))

        # Target & Stop-Loss anchored by ATR
        if style == "DELIVERY_SWING":
            target_move = max(price * 0.035, item["atr_val"] * 1.8)
            sl_move = target_move * 0.5
        else:
            target_move = max(price * 0.013, item["atr_val"] * 0.6)
            sl_move = target_move * 0.5

        target_price = round(price - target_move, 2) if direction == "SHORT" else round(price + target_move, 2)
        sl_price = round(price + sl_move, 2) if direction == "SHORT" else round(price - sl_move, 2)

        pnl = calculate_groww_charges(price, target_price, qty, mode=style)
        item.update({
            "style": style, "direction": direction, "win_prob": win_prob,
            "reason": reason, "target_price": target_price, "sl_price": sl_price, **pnl
        })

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
        "currency": currency,
        "market_trend": market_trend,
        "model_used": model_name,
        "ai_error": ai_error
    }