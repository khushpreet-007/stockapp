import re
import time
import logging
import urllib.parse
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional
import requests
import feedparser
import pandas as pd
from vertex_client import analyze_stocks_with_gemini, ask_emergency_trade_advisor

logger = logging.getLogger("stockapp")

# --- CALIBRATED RISK & CAPITAL SETTINGS ---
CAPITAL_INR = 50000            # Max capital per trade
MAX_RISK_PER_TRADE_INR = 450   # Capped max loss if Stop-Loss hits (~₹450 max loss vs ~₹600-₹900 target)
MAX_RISK_PER_TRADE_USD = 30

CIRCUIT_PRONE_TICKERS = {"SUZLON", "RVNL", "IRFC", "BDL", "GRSE", "COCHINSHIP", "MAZDOCK", "PAYTM"}

WATCHLIST = {
    "IN": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        "ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
        "ITC.NS", "KOTAKBANK.NS", "AXISBANK.NS", "HINDUNILVR.NS",
        "BAJFINANCE.NS", "BAJAJFINSV.NS", "INDUSINDBK.NS",
        "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "SHRIRAMFIN.NS",
        "CHOLAFIN.NS", "MUTHOOTFIN.NS", "FEDERALBNK.NS",
        "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTIM.NS",
        "PERSISTENT.NS", "COFORGE.NS", "MPHASIS.NS",
        "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS",
        "LUPIN.NS", "AUROPHARMA.NS", "APOLLOHOSP.NS",
        "MAXHEALTH.NS", "ZYDUSLIFE.NS",
        "MARUTI.NS", "M&M.NS", "TATAMOTORS.NS", "HEROMOTOCO.NS",
        "EICHERMOT.NS", "BAJAJ-AUTO.NS", "TVSMOTOR.NS",
        "ASHOKLEY.NS", "BOSCHLTD.NS",
        "HAL.NS", "BEL.NS", "BHEL.NS", "BDL.NS",
        "MAZDOCK.NS", "COCHINSHIP.NS", "GRSE.NS",
        "POWERINDIA.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "POWERGRID.NS",
        "NTPC.NS", "TATAPOWER.NS", "ADANIPOWER.NS",
        "JSWENERGY.NS", "GAIL.NS", "PETRONET.NS",
        "ADANIPORTS.NS", "ULTRACEMCO.NS", "GRASIM.NS",
        "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS",
        "JINDALSTEL.NS", "SIEMENS.NS", "ABB.NS",
        "CUMMINSIND.NS", "POLYCAB.NS",
        "NESTLEIND.NS", "BRITANNIA.NS", "TITAN.NS",
        "ASIANPAINT.NS", "PIDILITIND.NS", "TRENT.NS",
        "DMART.NS", "NYKAA.NS",
        "ETERNAL.NS", "SWIGGY.NS", "PAYTM.NS", "INDUSTOWER.NS",
        "SRF.NS", "DEEPAKNTR.NS", "NAVINFLUOR.NS",
        "PIIND.NS", "ATUL.NS",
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


def _get_market_day_fraction(market: str) -> float:
    """
    Calculates what fraction (0.12 to 1.0) of the trading day has elapsed right now
    so morning RVOL is compared against morning volume, not a full 6-hour day!
    """
    now_utc = datetime.now(timezone.utc)
    if market == "IN":
        ist = now_utc + timedelta(hours=5, minutes=30)
        if ist.weekday() >= 5:
            return 1.0
        mins = (ist.hour * 60 + ist.minute) - (9 * 60 + 15)
        if 0 < mins < 375:
            return max(0.12, mins / 375.0)
        return 1.0
    else:
        est = now_utc - timedelta(hours=4)
        if est.weekday() >= 5:
            return 1.0
        mins = (est.hour * 60 + est.minute) - (9 * 60 + 30)
        if 0 < mins < 390:
            return max(0.12, mins / 390.0)
        return 1.0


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
    encoded = urllib.parse.quote(ticker, safe=".")
    ts = int(time.time())
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range={range_str}&interval={interval}&_={ts}"
    resp = requests.get(url, headers=HEADERS, timeout=8)
    resp.raise_for_status()
    return resp.json()["chart"]["result"][0]


def fetch_daily_ohlcv_with_meta(ticker: str) -> tuple[pd.DataFrame, dict]:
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

        latest_date = df5["ts"].dt.date.iloc[-1]
        today_df = df5[df5["ts"].dt.date == latest_date].copy()
        if len(today_df) < 3:
            return None

        tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
        cum_vol = today_df["Volume"].sum()
        intraday_vwap = float((tp * today_df["Volume"]).sum() / cum_vol) if cum_vol > 0 else float(today_df["Close"].iloc[-1])

        orh = float(today_df["High"].iloc[:3].max())
        orl = float(today_df["Low"].iloc[:3].min())

        curr_close = float(today_df["Close"].iloc[-1])
        prev_3_close = float(today_df["Close"].iloc[-3])
        # Allow tiny 0.15% consolidation pullback as long as it isn't actively dumping
        is_not_dumping = curr_close >= (prev_3_close * 0.9985)
        is_not_bouncing = curr_close <= (prev_3_close * 1.0015)

        recent_low = float(today_df["Low"].tail(6).min())
        recent_high = float(today_df["High"].tail(6).max())

        return {
            "intraday_vwap": round(intraday_vwap, 2),
            "above_intraday_vwap": curr_close >= (intraday_vwap * 0.999),
            "above_orh": curr_close > orh,
            "below_orl": curr_close < orl,
            "is_not_dumping": is_not_dumping,
            "is_not_bouncing": is_not_bouncing,
            "recent_5m_low": round(recent_low, 2),
            "recent_5m_high": round(recent_high, 2),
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
        trend = "BULLISH" if (curr > ema9 and chg_pct >= -0.25) else "BEARISH"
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

    momentum_pct = ((curr_price - curr_open) / curr_open) * 100
    day_change_pct = ((curr_price - prev_close) / prev_close) * 100

    # Time-of-Day Adjusted RVOL (So 9:45 AM volume is compared fairly against 9:45 AM pace!)
    avg_vol = float(df["Volume"].iloc[-15:-1].mean())
    curr_vol = float(meta.get("regularMarketVolume") or df["Volume"].iloc[-1])
    day_fraction = _get_market_day_fraction(market)
    expected_vol_by_now = avg_vol * day_fraction
    rvol = curr_vol / expected_vol_by_now if expected_vol_by_now > 0 else 1.0

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    vol_5d = df["Volume"].tail(5).sum()
    vwap = float((typical_price * df["Volume"]).tail(5).sum() / vol_5d) if vol_5d > 0 else curr_price
    above_vwap = curr_price >= vwap

    rsi_14 = compute_rsi_14(df["Close"])
    ema_9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
    ema_20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema_bullish = ema_9 > ema_20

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

    # Pace-adjusted turnover so morning liquidity isn't penalized
    projected_daily_vol = curr_vol / day_fraction
    turnover_unit = (curr_price * projected_daily_vol) / 1e7 if market == "IN" else (curr_price * projected_daily_vol) / 1e6
    spread_quality = "NARROW" if turnover_unit >= 25 else "WIDE"

    # --- CALIBRATED SCORING (75+ is achievable for top 2-4 stocks daily) ---
    base_score = 0
    if rvol >= 1.8:
        base_score += 24
    elif rvol >= 1.25:
        base_score += 18
    elif rvol >= 0.9:
        base_score += 12

    if atr_pct >= 1.1:
        base_score += 6
    if spread_quality == "NARROW":
        base_score += 6
    else:
        base_score -= 15

    # Bullish Score
    bull_score = base_score
    if day_change_pct >= 0.35 and momentum_pct >= 0.15:
        bull_score += 15
    elif day_change_pct < -0.1:
        bull_score -= 18  # Don't buy red stocks

    if above_vwap:
        bull_score += 14
    if ema_bullish:
        bull_score += 14
    if 50 <= rsi_14 <= 72:
        bull_score += 12
    if pdh_breakout:
        bull_score += 10
    if market_trend_dir == "BULLISH":
        bull_score += 5

    # Bearish Score
    bear_score = base_score
    if day_change_pct <= -0.35 and momentum_pct <= -0.15:
        bear_score += 15
    elif day_change_pct > 0.1:
        bear_score -= 18

    if not above_vwap:
        bear_score += 14
    if not ema_bullish:
        bear_score += 14
    if 28 <= rsi_14 <= 50:
        bear_score += 12
    if pdl_breakdown:
        bear_score += 10
    if market_trend_dir == "BEARISH":
        bear_score += 5

    bias = "BUY" if bull_score >= bear_score else "SHORT"
    score = max(bull_score, bear_score)

    max_safe_move = 4.2 if clean_ticker in CIRCUIT_PRONE_TICKERS else 6.0
    is_overextended = abs(day_change_pct) > max_safe_move or rsi_14 > 76 or rsi_14 < 24
    if is_overextended:
        score -= 25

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

    init_msg = "[START] Scanning %d unique stocks (%s) | Max Loss Cap: %s%d/trade" % (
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

    stage2_candidates = sorted(stage1_list, key=lambda x: x["quant_score"], reverse=True)[:16]

    # STAGE 2: Verify with Today's 5-Minute Candles
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {
            pool.submit(fetch_today_5m_intraday_metrics, item["raw_ticker"]): item
            for item in stage2_candidates
        }
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            m5 = fut.result()
            if m5:
                item["vwap"] = m5["intraday_vwap"]
                item["above_vwap"] = m5["above_intraday_vwap"]
                item["is_not_dumping"] = m5["is_not_dumping"]
                item["is_not_bouncing"] = m5["is_not_bouncing"]
                item["recent_5m_low"] = m5["recent_5m_low"]
                item["recent_5m_high"] = m5["recent_5m_high"]

                if item["bias"] == "BUY":
                    if not m5["above_intraday_vwap"] or not m5["is_not_dumping"]:
                        item["quant_score"] = max(15, item["quant_score"] - 25)
                    elif m5["above_orh"]:
                        item["quant_score"] = min(95, item["quant_score"] + 6)
                else:
                    if m5["above_intraday_vwap"] or not m5["is_not_bouncing"]:
                        item["quant_score"] = max(15, item["quant_score"] - 25)
                    elif m5["below_orl"]:
                        item["quant_score"] = min(95, item["quant_score"] + 6)

    quant_list = sorted(stage2_candidates, key=lambda x: x["quant_score"], reverse=True)[:top_n]
    top_tickers_str = ", ".join(["%s(%s @ %s)" % (x["ticker"], x["quant_score"], x["price"]) for x in quant_list])
    q_msg = "[5-MIN VERIFIED] Top %d live stocks: %s" % (len(quant_list), top_tickers_str)
    logger.info(q_msg)
    logs.append(q_msg)

    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {pool.submit(fetch_free_news, item["ticker"], market): item for item in quant_list}
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            try:
                item["headlines"] = fut.result()
            except Exception:
                item["headlines"] = []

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
            if item["quant_score"] >= 75 and item["rvol"] >= 1.25:
                style, direction, win_prob = "INTRADAY", item["bias"], item["quant_score"]
            elif item["quant_score"] >= 75 and item["ema_bullish"] and 50 <= item["rsi_14"] <= 70:
                style, direction, win_prob = "DELIVERY_SWING", "BUY", item["quant_score"]
            else:
                style, direction, win_prob = "AVOID", "AVOID", min(50, item["quant_score"])
            reason = item["headlines"][0] if item["headlines"] else "Live 5-min & daily trend setup"

        # --- SMART SAFETY OVERRIDES (Blocks falling knives & DIXON ceiling traps, allows HAL/TCS breakouts!) ---
        if item["spread_quality"] == "WIDE":
            style, direction, win_prob, reason = "AVOID", "AVOID", 45, "Skipped: Low liquidity / wide spread."
        elif item["is_overextended"]:
            style, direction, win_prob, reason = "AVOID", "AVOID", 45, f"Skipped: Overextended ({item['day_change_pct']}%, RSI {item['rsi_14']})."
        elif direction == "BUY" and (not item["above_vwap"] or not item.get("is_not_dumping", True) or item["day_change_pct"] < 0):
            style, direction, win_prob, reason = "AVOID", "AVOID", 45, "Skipped: Price is below Today's VWAP or dipping."
        elif direction == "SHORT" and (item["above_vwap"] or not item.get("is_not_bouncing", True) or item["day_change_pct"] > 0):
            style, direction, win_prob, reason = "AVOID", "AVOID", 45, "Skipped: Price is above Today's VWAP."
        elif style == "DELIVERY_SWING" and direction != "BUY":
            style, direction, win_prob = "AVOID", "AVOID", 45

        price = item["price"]
        is_high_volume_breakout = item["pdh_breakout"] and item["rvol"] >= 1.35 and item["above_vwap"]

        if style == "DELIVERY_SWING":
            # Realistic 2.5% to 3.5% swing target
            raw_target = price + min(price * 0.035, max(price * 0.025, item["atr_val"] * 1.2))
            # Only cap at 40-day resistance if NOT a high-volume breakout
            if item["resistance"] > price * 1.005 and not is_high_volume_breakout:
                target_price = min(raw_target, item["resistance"] * 0.996)
            else:
                target_price = raw_target

            upside_pct = ((target_price - price) / price) * 100
            if upside_pct < 1.8:
                style, direction, win_prob = "AVOID", "AVOID", 50
                reason = f"Skipped: 40-day Resistance at {item['resistance']} caps upside to {round(upside_pct, 1)}%."

            sl_move = max(price * 0.011, (target_price - price) * 0.5)
            sl_price = round(price - sl_move, 2)
            target_price = round(target_price, 2)
        else:
            # Intraday: Stop-loss 0.5% to 0.8%, Target 1.0% to 1.6% (Realistic 1:2 R:R)
            sl_dist = min(price * 0.008, max(price * 0.005, item["atr_val"] * 0.35))
            target_dist = sl_dist * 2.0

            if direction == "SHORT":
                sl_price = round(price + sl_dist, 2)
                target_price = round(price - target_dist, 2)
            else:
                raw_target = price + target_dist
                if item["near_resistance"] > price * 1.003 and not is_high_volume_breakout:
                    target_price = round(min(raw_target, item["near_resistance"] * 0.998), 2)
                else:
                    target_price = round(raw_target, 2)
                sl_price = round(price - sl_dist, 2)

                if style == "INTRADAY" and ((target_price - price) / price) * 100 < 0.75:
                    style, direction, win_prob = "AVOID", "AVOID", 50
                    reason = f"Skipped: Resistance at {item['near_resistance']} blocks intraday target."

        # Risk-Capped Position Sizing (Max loss ~₹450 if SL hits)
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

        min_net_profit = 180 if market == "IN" else 12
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