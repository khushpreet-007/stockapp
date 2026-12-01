import re
import time
import logging
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini, ask_emergency_trade_advisor

logger = logging.getLogger("stockapp")

# --- STRICT CAPITAL & LOSS PROTECTION SETTINGS ---
CAPITAL_INR = 50000            # Max capital allowed per trade
MAX_RISK_PER_TRADE_INR = 300   # NEVER lose more than ~₹300 if Stop-Loss hits!
MAX_RISK_PER_TRADE_USD = 25    # Max $25 risk per US trade

CIRCUIT_PRONE_TICKERS = {"SUZLON", "RVNL", "IRFC", "BDL", "GRSE", "COCHINSHIP", "MAZDOCK", "PAYTM"}

WATCHLIST = {
    "IN": [
        # Large Cap / Index Heavyweights
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        "ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
        "ITC.NS", "KOTAKBANK.NS", "AXISBANK.NS", "HINDUNILVR.NS",

        # Banking & Financial Services
        "BAJFINANCE.NS", "BAJAJFINSV.NS", "INDUSINDBK.NS",
        "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "SHRIRAMFIN.NS",
        "CHOLAFIN.NS", "MUTHOOTFIN.NS", "FEDERALBNK.NS",

        # IT & Technology
        "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTIM.NS",
        "PERSISTENT.NS", "COFORGE.NS", "MPHASIS.NS",

        # Pharma & Healthcare
        "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS",
        "LUPIN.NS", "AUROPHARMA.NS", "APOLLOHOSP.NS",
        "MAXHEALTH.NS", "ZYDUSLIFE.NS",

        # Automobile & EV
        "MARUTI.NS", "M&M.NS", "TATAMOTORS.NS", "HEROMOTOCO.NS",
        "EICHERMOT.NS", "BAJAJ-AUTO.NS", "TVSMOTOR.NS",
        "ASHOKLEY.NS", "BOSCHLTD.NS",

        # Defence & Aerospace
        "HAL.NS", "BEL.NS", "BHEL.NS", "BDL.NS",
        "MAZDOCK.NS", "COCHINSHIP.NS", "GRSE.NS",

        # Energy, Power & Heavy Electricals (Added Hitachi Energy: POWERINDIA.NS)
        "POWERINDIA.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "POWERGRID.NS",
        "NTPC.NS", "TATAPOWER.NS", "ADANIPOWER.NS",
        "JSWENERGY.NS", "GAIL.NS", "PETRONET.NS",

        # Infrastructure, Construction & Capital Goods
        "ADANIPORTS.NS", "ULTRACEMCO.NS", "GRASIM.NS",
        "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS",
        "JINDALSTEL.NS", "SIEMENS.NS", "ABB.NS",
        "CUMMINSIND.NS", "POLYCAB.NS",

        # FMCG & Consumer
        "NESTLEIND.NS", "BRITANNIA.NS", "TITAN.NS",
        "ASIANPAINT.NS", "PIDILITIND.NS", "TRENT.NS",
        "DMART.NS", "NYKAA.NS",

        # Telecom, Internet & New-Age
        "ETERNAL.NS", "SWIGGY.NS", "PAYTM.NS", "INDUSTOWER.NS",

        # Chemicals & Specialty Materials
        "SRF.NS", "DEEPAKNTR.NS", "NAVINFLUOR.NS",
        "PIIND.NS", "ATUL.NS",

        # High-Momentum / Mid-Cap Candidates
        "DIXON.NS", "VOLTAS.NS", "CROMPTON.NS",
        "BSE.NS", "CDSL.NS", "MCX.NS",
        "POLICYBZR.NS", "RVNL.NS", "IRFC.NS",
        "IRCTC.NS", "SUZLON.NS",
    ],
    "US": [
        "NVDA", "META", "GOOGL", "AAPL", "MSFT",
        "AMZN", "TSLA", "AMD", "NFLX", "AVGO",
        "ORCL", "CRM", "ADBE", "CSCO", "QCOM",
        "PLTR", "ARM", "MU", "SMCI", "ANET",
        "TSM", "ASML", "INTC", "MRVL", "SNPS",
        "CDNS", "AMAT", "LRCX", "KLAC",
        "NOW", "PANW", "CRWD", "SNOW", "DDOG",
        "NET", "MDB", "SHOP", "UBER", "APP",
        "JPM", "BAC", "GS", "MS", "V",
        "MA", "AXP", "COIN", "HOOD",
        "WMT", "COST", "HD", "MCD", "NKE",
        "DIS", "ABNB", "BKNG", "SBUX",
        "LLY", "NVO", "JNJ", "ABBV", "MRK",
        "UNH", "ISRG", "AMGN",
        "XOM", "CVX", "CAT", "GE", "GEV",
        "BA", "RTX", "LMT", "DE", "ETN",
        "MSTR", "RBLX", "IONQ", "RKLB",
        "ASTS", "SOFI", "RIVN", "LCID",
    ],
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def calculate_groww_charges(entry_price: float, target_price: float, qty: int, mode: str) -> dict:
    buy_val = entry_price * qty
    sell_val = target_price * qty
    turnover = buy_val + sell_val

    brok_buy = min(20.0, buy_val * 0.001)
    brok_sell = min(20.0, sell_val * 0.001)
    brokerage = brok_buy + brok_sell

    if mode == "DELIVERY_SWING":
        stt = turnover * 0.001
        stamp_duty = buy_val * 0.00015
    else:
        stt = sell_val * 0.00025
        stamp_duty = buy_val * 0.00003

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


def _yahoo_chart_request(ticker: str, range_str: str, interval: str) -> dict:
    """Thread-safe Yahoo Finance chart request with cache-busting timestamp."""
    encoded = urllib.parse.quote(ticker, safe=".")
    ts = int(time.time())
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range={range_str}&interval={interval}&_={ts}"
    resp = requests.get(url, headers=HEADERS, timeout=8)
    resp.raise_for_status()
    return resp.json()["chart"]["result"][0]


def fetch_daily_ohlcv_with_meta(ticker: str) -> tuple[pd.DataFrame, dict]:
    """Fetches 3-month daily candles (for true 60-day resistance/support) + live price meta."""
    result = _yahoo_chart_request(ticker, range_str="3mo", interval="1d")
    meta = result.get("meta", {})
    quote = result["indicators"]["quote"][0]

    df = pd.DataFrame({
        "Open": quote["open"],
        "High": quote["high"],
        "Low": quote["low"],
        "Close": quote["close"],
        "Volume": quote["volume"],
    }).dropna(subset=["Close", "High", "Low"])
    df["Volume"] = df["Volume"].fillna(0)

    live_price = meta.get("regularMarketPrice")
    if live_price and len(df) > 0:
        lp = float(live_price)
        df.iloc[-1, df.columns.get_loc("Close")] = lp
        if lp > float(df["High"].iloc[-1]):
            df.iloc[-1, df.columns.get_loc("High")] = lp
        if lp < float(df["Low"].iloc[-1]):
            df.iloc[-1, df.columns.get_loc("Low")] = lp

    return df, meta


def fetch_today_5m_intraday_metrics(ticker: str) -> Optional[dict]:
    """
    STAGE 2 VERIFICATION: Pulls LIVE 5-minute candles for TODAY's session.
    Computes TRUE Intraday VWAP, 15-min Opening Range, and whether the stock
    is currently rising or falling in the last 15 minutes (stops buying falling knives like NTPC!).
    """
    try:
        result = _yahoo_chart_request(ticker, range_str="5d", interval="5m")
        timestamps = result.get("timestamp", [])
        quote = result["indicators"]["quote"][0]
        if not timestamps:
            return None

        df5 = pd.DataFrame({
            "ts": pd.to_datetime(timestamps, unit="s"),
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        }).dropna(subset=["Close", "High", "Low"])
        df5["Volume"] = df5["Volume"].fillna(0)
        if df5.empty:
            return None

        # Isolate ONLY the latest trading day's 5-min candles
        latest_date = df5["ts"].dt.date.iloc[-1]
        today_df = df5[df5["ts"].dt.date == latest_date].copy()
        if len(today_df) < 3:
            return None

        # 1. TRUE Today's Intraday VWAP (from 9:15 AM open)
        tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
        cum_vol = today_df["Volume"].sum()
        intraday_vwap = float((tp * today_df["Volume"]).sum() / cum_vol) if cum_vol > 0 else float(today_df["Close"].iloc[-1])

        # 2. First 15-Minute Opening Range High (ORH) & Low (ORL)
        orh = float(today_df["High"].iloc[:3].max())
        orl = float(today_df["Low"].iloc[:3].min())

        # 3. Live 15-Minute Micro-Trend (Is it ACTUALLY going up right now or dumping?)
        curr_close = float(today_df["Close"].iloc[-1])
        prev_3_close = float(today_df["Close"].iloc[-3])
        is_rising_now = curr_close >= prev_3_close
        is_falling_now = curr_close <= prev_3_close

        # 4. Recent 30-min Intraday Swing Low & High (for tight, realistic Intraday Stop-Loss)
        recent_low = float(today_df["Low"].tail(6).min())
        recent_high = float(today_df["High"].tail(6).max())

        return {
            "intraday_vwap": round(intraday_vwap, 2),
            "above_intraday_vwap": curr_close > intraday_vwap,
            "above_orh": curr_close > orh,
            "below_orl": curr_close < orl,
            "is_rising_now": is_rising_now,
            "is_falling_now": is_falling_now,
            "recent_5m_low": round(recent_low, 2),
            "recent_5m_high": round(recent_high, 2),
            "today_open": round(float(today_df["Open"].iloc[0]), 2),
        }
    except Exception:
        return None


def fetch_market_trend(market: str) -> dict:
    idx_ticker = "^NSEI" if market == "IN" else "^IXIC"
    idx_name = "NIFTY 50" if market == "IN" else "NASDAQ"
    try:
        df, meta = fetch_daily_ohlcv_with_meta(idx_ticker)
        curr = float(meta.get("regularMarketPrice") or df["Close"].iloc[-1])
        prev = float(meta.get("chartPreviousClose") or df["Close"].iloc[-2])
        ema9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
        chg_pct = ((curr - prev) / prev) * 100
        trend = "BULLISH" if (curr > ema9 and chg_pct >= -0.2) else "BEARISH"
        return {
            "index": idx_name,
            "trend": trend,
            "change_pct": round(chg_pct, 2),
            "level": round(curr, 2),
        }
    except Exception:
        return {"index": idx_name, "trend": "NEUTRAL", "change_pct": 0.0, "level": 0.0}


def fetch_free_news(ticker: str, market: str) -> List[str]:
    clean_name = ticker.replace(".NS", "")
    query = (clean_name + " stock NSE") if market == "IN" else (clean_name + " stock")
    encoded = urllib.parse.quote(query)
    rss_url = (
        "https://news.google.com/rss/search?q="
        + encoded
        + "+when:2d&hl=en-IN&gl=IN&ceid=IN:en"
    )
    try:
        resp = requests.get(rss_url, headers=HEADERS, timeout=5)
        feed = feedparser.parse(resp.content)
        return [entry.title for entry in feed.entries[:3]]
    except Exception:
        return []


def compute_rsi_14(series: pd.Series) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    last_loss = float(loss.iloc[-1])
    if last_loss == 0:
        return 100.0
    rs = float(gain.iloc[-1]) / last_loss
    return round(100 - (100 / (1 + rs)), 1)


def compute_single_stock_metrics(ticker: str, market: str, market_trend_dir: str = "NEUTRAL") -> Optional[Dict]:
    """STAGE 1: Fast daily + live price scan across the entire watchlist (NO artificial bonuses)."""
    df, meta = fetch_daily_ohlcv_with_meta(ticker)
    if len(df) < 25:
        return None

    clean_ticker = ticker.replace(".NS", "")
    curr_price = float(meta.get("regularMarketPrice") or df["Close"].iloc[-1])
    prev_close = float(meta.get("chartPreviousClose") or df["Close"].iloc[-2])
    curr_open = float(df["Open"].iloc[-1]) or prev_close

    pdh = float(df["High"].iloc[-2])
    pdl = float(df["Low"].iloc[-2])
    pdh_breakout = curr_price > pdh
    pdl_breakdown = curr_price < pdl

    # Real today's move (from open and from yesterday's close)
    momentum_pct = ((curr_price - curr_open) / curr_open) * 100
    day_change_pct = ((curr_price - prev_close) / prev_close) * 100

    avg_vol = float(df["Volume"].iloc[-15:-1].mean())
    curr_vol = float(meta.get("regularMarketVolume") or df["Volume"].iloc[-1])
    rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

    # 5-day proxy VWAP (will be upgraded to TRUE 5-min Intraday VWAP in Stage 2!)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    vol_5d = df["Volume"].tail(5).sum()
    vwap = float((typical_price * df["Volume"]).tail(5).sum() / vol_5d) if vol_5d > 0 else curr_price
    above_vwap = curr_price > vwap

    rsi_14 = compute_rsi_14(df["Close"])
    ema_9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
    ema_20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema_bullish = ema_9 > ema_20

    # REAL Resistance & Support using 40-day swing levels (stops DIXON 1-year-high fantasy targets!)
    support = float(df["Low"].iloc[-15:-1].min())
    resistance = float(df["High"].iloc[-41:-1].max())
    near_resistance = float(df["High"].iloc[-15:-1].max())

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr_val = float(tr.tail(14).mean())
    atr_pct = (atr_val / curr_price) * 100

    turnover_unit = (curr_price * curr_vol) / 1e7 if market == "IN" else (curr_price * curr_vol) / 1e6
    spread_quality = "NARROW" if turnover_unit >= 30 else "WIDE"

    # Distance to real resistance
    room_to_res_pct = ((resistance - curr_price) / curr_price) * 100

    # --- PURE OBJECTIVE SCORING (ZERO artificial large-cap bonus) ---
    base_score = 0
    if rvol >= 2.0:
        base_score += 24
    elif rvol >= 1.4:
        base_score += 18
    elif rvol >= 1.0:
        base_score += 10

    if atr_pct >= 1.2:
        base_score += 5
    if spread_quality == "NARROW":
        base_score += 5
    else:
        base_score -= 15

    # Bullish Score: MUST actually be green today (day_change_pct > 0.4% and momentum > 0.2%)
    bull_score = base_score
    if day_change_pct >= 0.5 and momentum_pct >= 0.25:
        bull_score += 16
    elif day_change_pct < 0:
        bull_score -= 20  # Never score a red/falling stock high for BUY!

    if above_vwap:
        bull_score += 12
    if ema_bullish:
        bull_score += 12
    if 52 <= rsi_14 <= 68:
        bull_score += 12
    if pdh_breakout:
        bull_score += 12
    if room_to_res_pct >= 1.5:
        bull_score += 6
    if market_trend_dir == "BULLISH":
        bull_score += 5

    # Bearish Score (Intraday SHORT only on genuine breakdown)
    bear_score = base_score
    if day_change_pct <= -0.5 and momentum_pct <= -0.25:
        bear_score += 16
    elif day_change_pct > 0:
        bear_score -= 20

    if not above_vwap:
        bear_score += 12
    if not ema_bullish:
        bear_score += 12
    if 32 <= rsi_14 <= 48:
        bear_score += 12
    if pdl_breakdown:
        bear_score += 12
    if market_trend_dir == "BEARISH":
        bear_score += 5

    bias = "BUY" if bull_score >= bear_score else "SHORT"
    score = max(bull_score, bear_score)

    # Circuit & Overextension Protection (Never chase already-pumped stocks)
    max_safe_move = 4.0 if clean_ticker in CIRCUIT_PRONE_TICKERS else 5.5
    is_overextended = abs(day_change_pct) > max_safe_move or rsi_14 > 74 or rsi_14 < 26
    if is_overextended:
        score -= 30

    return {
        "raw_ticker": ticker,
        "ticker": clean_ticker,
        "price": round(curr_price, 2),
        "rvol": round(rvol, 2),
        "momentum_pct": round(momentum_pct, 2),
        "day_change_pct": round(day_change_pct, 2),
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
        "near_resistance": round(near_resistance, 2),
        "room_to_res_pct": round(room_to_res_pct, 2),
        "is_overextended": is_overextended,
        "atr_val": round(atr_val, 2),
        "atr_pct": round(atr_pct, 2),
        "spread_quality": spread_quality,
        "bias": bias,
        "quant_score": max(10, min(95, score)),
    }


def run_intraday_screener(
    market: str = "IN",
    model_name: str = "gemini-4-argon",
    top_n: int = 12,
) -> dict:
    start_ts = time.time()
    logs: List[str] = []

    raw_tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    tickers = list(dict.fromkeys(raw_tickers))
    currency = "₹" if market == "IN" else "$"
    capital = CAPITAL_INR if market == "IN" else 2000
    max_risk = MAX_RISK_PER_TRADE_INR if market == "IN" else MAX_RISK_PER_TRADE_USD

    init_msg = "[START] Scanning %d unique stocks (%s) | Max Risk Cap: %s%d/trade" % (
        len(tickers), market, currency, max_risk
    )
    logger.info(init_msg)
    logs.append(init_msg)

    market_trend = fetch_market_trend(market)
    trend_msg = "[INDEX] %s is %s (%s%%) at %s." % (
        market_trend["index"], market_trend["trend"], market_trend["change_pct"], market_trend["level"]
    )
    logger.info(trend_msg)
    logs.append(trend_msg)

    # STAGE 1: Fast Daily + Live Price Scan across all tickers
    stage1_list = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        future_to_ticker = {
            pool.submit(compute_single_stock_metrics, ticker, market, market_trend["trend"]): ticker
            for ticker in tickers
        }
        for fut in as_completed(future_to_ticker):
            tkr = future_to_ticker[fut]
            try:
                metrics = fut.result()
                if metrics:
                    stage1_list.append(metrics)
            except Exception as e:
                logger.warning("[DATA] Skipped %s (%s)", tkr, type(e).__name__)

    # Take Top 18 for Stage 2 Deep 5-Minute Intraday Verification
    stage2_candidates = sorted(stage1_list, key=lambda x: x["quant_score"], reverse=True)[:18]

    # STAGE 2: Pull TRUE Today's 5-Minute Candles (Real Intraday VWAP + Last 15-Min Trend)
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {
            pool.submit(fetch_today_5m_intraday_metrics, item["raw_ticker"]): item
            for item in stage2_candidates
        }
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            m5 = fut.result()
            if m5:
                # Replace 5-day proxy VWAP with TRUE Today's 9:15 AM Intraday VWAP!
                item["vwap"] = m5["intraday_vwap"]
                item["above_vwap"] = m5["above_intraday_vwap"]
                item["above_orh"] = m5["above_orh"]
                item["below_orl"] = m5["below_orl"]
                item["is_rising_now"] = m5["is_rising_now"]
                item["is_falling_now"] = m5["is_falling_now"]
                item["recent_5m_low"] = m5["recent_5m_low"]
                item["recent_5m_high"] = m5["recent_5m_high"]

                # Re-score using LIVE 5-min truth (kills falling knives immediately!)
                if item["bias"] == "BUY":
                    if not m5["above_intraday_vwap"] or not m5["is_rising_now"]:
                        item["quant_score"] = max(10, item["quant_score"] - 35)
                    elif m5["above_orh"]:
                        item["quant_score"] = min(95, item["quant_score"] + 8)
                else:
                    if m5["above_intraday_vwap"] or not m5["is_falling_now"]:
                        item["quant_score"] = max(10, item["quant_score"] - 35)
                    elif m5["below_orl"]:
                        item["quant_score"] = min(95, item["quant_score"] + 8)

    # Re-sort after Stage 2 live 5-min verification and take Top N
    quant_list = sorted(stage2_candidates, key=lambda x: x["quant_score"], reverse=True)[:top_n]
    top_tickers_str = ", ".join(["%s(%s @ %s)" % (x["ticker"], x["quant_score"], x["price"]) for x in quant_list])
    q_msg = "[5-MIN VERIFIED] Top %d live stocks: %s" % (len(quant_list), top_tickers_str)
    logger.info(q_msg)
    logs.append(q_msg)

    # Fetch News for Top N
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {pool.submit(fetch_free_news, item["ticker"], market): item for item in quant_list}
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            try:
                item["headlines"] = fut.result()
            except Exception:
                item["headlines"] = []

    # Call Gemini AI
    ai_error, switch_notice, actual_model = "", "", model_name
    try:
        ai_map, actual_model, switch_notice = analyze_stocks_with_gemini(
            quant_list, market_trend, logs=logs, model_name=model_name
        )
    except Exception as e:
        ai_error = "%s: %s" % (type(e).__name__, e)
        logger.error("[AI ERROR] %s", ai_error)
        logs.append("[AI ERROR] " + ai_error)
        ai_map = {}

    intraday_picks, delivery_picks, avoid_list = [], [], []

    for item in quant_list:
        ai = ai_map.get(item["ticker"])
        if ai:
            style, direction, win_prob, reason = ai.trade_style, ai.direction, ai.win_probability, ai.reason
        else:
            if item["quant_score"] >= 75 and item["rvol"] >= 1.3:
                style, direction, win_prob = "INTRADAY", item["bias"], item["quant_score"]
            elif item["quant_score"] >= 75 and item["ema_bullish"] and 52 <= item["rsi_14"] <= 68:
                style, direction, win_prob = "DELIVERY_SWING", "BUY", item["quant_score"]
            else:
                style, direction, win_prob = "AVOID", "AVOID", min(50, item["quant_score"])
            reason = item["headlines"][0] if item["headlines"] else "Live 5-min & daily trend setup"

        # --- HARD CAPITAL-PROTECTION OVERRIDES (Python ALWAYS wins over AI hallucinations) ---
        if item["spread_quality"] == "WIDE":
            style, direction, win_prob, reason = "AVOID", "AVOID", 40, "Blocked: Low liquidity / wide spread."
        elif item["is_overextended"]:
            style, direction, win_prob, reason = "AVOID", "AVOID", 40, f"Blocked: Already stretched ({item['day_change_pct']}%, RSI {item['rsi_14']})."
        elif direction == "BUY" and (not item["above_vwap"] or not item.get("is_rising_now", True) or item["day_change_pct"] <= 0):
            style, direction, win_prob, reason = "AVOID", "AVOID", 40, "Blocked: Price is below live Intraday VWAP or falling in last 15 mins."
        elif direction == "SHORT" and (item["above_vwap"] or not item.get("is_falling_now", True) or item["day_change_pct"] >= 0):
            style, direction, win_prob, reason = "AVOID", "AVOID", 40, "Blocked: Price is above live Intraday VWAP or bouncing."
        elif style == "DELIVERY_SWING" and direction != "BUY":
            style, direction, win_prob = "AVOID", "AVOID", 40

        price = item["price"]

        # --- REALISTIC, RESISTANCE-CAPPED TARGETS & TIGHT STOP-LOSS (Fixes DIXON fantasy target!) ---
        if style == "DELIVERY_SWING":
            # Realistic 2-3 day move: 2.2% to 3.5% max, STRICTLY capped below 40-day resistance!
            raw_target = price + min(price * 0.035, max(price * 0.022, item["atr_val"] * 1.1))
            # If stock is below 40-day resistance, never set target higher than resistance!
            if item["resistance"] > price * 1.005:
                target_price = min(raw_target, item["resistance"] * 0.995)
            else:
                target_price = raw_target  # Fresh breakout above 40-day high

            upside_pct = ((target_price - price) / price) * 100
            if upside_pct < 1.8:
                # Not enough room before hitting Resistance ceiling (like DIXON!)
                style, direction, win_prob = "AVOID", "AVOID", 45
                reason = f"Blocked: Too close to Resistance ({item['resistance']}) — only {round(upside_pct, 1)}% room left."

            sl_move = max(price * 0.012, (target_price - price) * 0.5)  # Strict 1:2 R:R
            sl_price = round(price - sl_move, 2)
            target_price = round(target_price, 2)
        else:
            # Intraday: Tight SL placed just below live 5-min swing low or VWAP (0.4% to 0.7% max!)
            if direction == "SHORT":
                sl_dist = min(price * 0.007, max(price * 0.004, item.get("recent_5m_high", price * 1.005) - price))
                target_dist = min(price * 0.015, sl_dist * 2.0)  # Strict 1:2 R:R, realistic 0.8%-1.5% target
                sl_price = round(price + sl_dist, 2)
                target_price = round(price - target_dist, 2)
            else:
                sl_dist = min(price * 0.007, max(price * 0.004, price - item.get("recent_5m_low", price * 0.995)))
                target_dist = min(price * 0.015, sl_dist * 2.0)
                raw_target = price + target_dist
                # Cap intraday BUY target below nearby resistance if not already broken out
                if item["near_resistance"] > price * 1.005:
                    target_price = round(min(raw_target, item["near_resistance"] * 0.997), 2)
                else:
                    target_price = round(raw_target, 2)
                sl_price = round(price - sl_dist, 2)

                if style == "INTRADAY" and ((target_price - price) / price) * 100 < 0.7:
                    style, direction, win_prob = "AVOID", "AVOID", 45
                    reason = f"Blocked: Immediate resistance at {item['near_resistance']} limits intraday reward."

        # --- RISK-BASED POSITION SIZING (Caps max loss at ~₹300 per trade!) ---
        risk_per_share = max(0.05, abs(price - sl_price))
        qty_by_capital = max(1, int(capital // price))
        qty_by_risk = max(1, int(max_risk // risk_per_share))
        qty = min(qty_by_capital, qty_by_risk)

        pnl = calculate_groww_charges(price, target_price, qty, mode=style)
        item.update({
            "style": style,
            "direction": direction,
            "win_prob": win_prob,
            "reason": reason,
            "target_price": target_price,
            "sl_price": sl_price,
            **pnl,
        })

        # Only show in Green if Profit is genuinely worth the fees (>= ₹250 net or >= $15 net)
        min_net_profit = 250 if market == "IN" else 15
        if win_prob >= 75 and style == "INTRADAY" and direction in ("BUY", "SHORT") and item["net_profit"] >= min_net_profit:
            intraday_picks.append(item)
        elif win_prob >= 75 and style == "DELIVERY_SWING" and direction == "BUY" and item["net_profit"] >= min_net_profit:
            delivery_picks.append(item)
        else:
            item["is_red"] = win_prob <= 55
            avoid_list.append(item)

    elapsed = round(time.time() - start_ts, 2)
    fin_msg = (
        "[DONE] Scan finished in %ss (model='%s') | Intraday: %d | Delivery: %d | Avoid/Wait: %d"
        % (elapsed, actual_model, len(intraday_picks), len(delivery_picks), len(avoid_list))
    )
    logger.info(fin_msg)
    logs.append(fin_msg)

    return {
        "intraday": intraday_picks,
        "delivery": delivery_picks,
        "others": avoid_list,
        "capital": capital,
        "currency": currency,
        "market_trend": market_trend,
        "model_used": actual_model,
        "switch_notice": switch_notice,
        "ai_error": ai_error,
        "logs": logs,
    }


def handle_emergency_chat(question: str, market: str, model_name: str) -> dict:
    upper_q = question.upper()
    live_context = {"market": market}

    all_tickers = list(dict.fromkeys(WATCHLIST["IN"] + WATCHLIST["US"]))
    for t in all_tickers:
        clean = t.replace(".NS", "")
        pattern = r"\b" + re.escape(clean) + r"\b"
        if re.search(pattern, upper_q):
            try:
                mkt = "IN" if t.endswith(".NS") else "US"
                metrics = compute_single_stock_metrics(t, mkt)
                m5 = fetch_today_5m_intraday_metrics(t)
                if metrics and m5:
                    metrics.update(m5)
                live_context[clean] = metrics
                logger.info("[CHAT] Attached live 5-min + daily technicals for %s", clean)
            except Exception:
                pass

    return ask_emergency_trade_advisor(question, live_context, model_name=model_name)