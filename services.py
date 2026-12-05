"""
Stock screener service.

Important:
- setup_score / win_prob is a rule-based ranking score, NOT a calibrated win probability.
- Intraday decisions require valid same-session 5-minute data.
- Stocks that do not qualify for execution remain visible in watchlist/others.
- Validate all thresholds with historical and paper-trading results before using real capital.
"""
import logging
import re
import time
import urllib.parse
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

import feedparser
import pandas as pd
import requests

from vertex_client import analyze_stocks_with_gemini, ask_emergency_trade_advisor

logger = logging.getLogger("stockapp")

CAPITAL_INR = 50000
MAX_RISK_PER_TRADE_INR = 450
MAX_RISK_PER_TRADE_USD = 30

# These are screening parameters, not universal trading truths.
MIN_TURNOVER_CRORE_IN = 12.0
MIN_TURNOVER_MILLION_US = 8.0
MIN_INTRADAY_RVOL = 1.20
MIN_EXECUTION_SCORE = 75
WATCHLIST_SCORE = 60
MAX_STAGE2_CANDIDATES = 30

CIRCUIT_PRONE_TICKERS = {
    "SUZLON", "RVNL", "IRFC", "BDL", "GRSE", "COCHINSHIP",
    "MAZDOCK", "PAYTM",
}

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


def _market_timezone(market: str) -> ZoneInfo:
    return ZoneInfo("Asia/Kolkata" if market == "IN" else "America/New_York")


def _get_market_day_fraction(market: str) -> float:
    """Approximate fraction of the regular session elapsed; handles US DST."""
    now = datetime.now(_market_timezone(market))
    if now.weekday() >= 5:
        return 1.0

    start_minute = 9 * 60 + (15 if market == "IN" else 30)
    session_minutes = 375 if market == "IN" else 390
    elapsed = now.hour * 60 + now.minute - start_minute
    if elapsed <= 0:
        return 0.12
    if elapsed >= session_minutes:
        return 1.0
    return max(0.12, min(1.0, elapsed / session_minutes))


def calculate_groww_charges(
    entry_price: float, target_price: float, qty: int, mode: str
) -> dict:
    """Approximate India charges. Verify against the broker contract note."""
    if qty <= 0:
        return {"qty": 0, "total_charges": 0.0, "net_profit": 0.0}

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
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?range={range_str}&interval={interval}&_={int(time.time())}"
    )
    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()
    payload = response.json()
    results = payload.get("chart", {}).get("result") or []
    if not results:
        error = payload.get("chart", {}).get("error")
        raise RuntimeError(f"No Yahoo chart data for {ticker}: {error}")
    return results[0]


def fetch_daily_ohlcv_with_meta(ticker: str) -> tuple[pd.DataFrame, dict]:
    result = _yahoo_chart_request(ticker, "3mo", "1d")
    meta = result.get("meta", {})
    quote_list = result.get("indicators", {}).get("quote") or []
    if not quote_list:
        raise RuntimeError(f"Missing daily quote data for {ticker}")
    quote = quote_list[0]
    df = pd.DataFrame({
        "Open": quote.get("open"),
        "High": quote.get("high"),
        "Low": quote.get("low"),
        "Close": quote.get("close"),
        "Volume": quote.get("volume"),
    }).dropna(subset=["Close", "High", "Low"])
    if df.empty:
        raise RuntimeError(f"Empty daily candles for {ticker}")
    df["Volume"] = df["Volume"].fillna(0)

    # Only overwrite today's candle when Yahoo says the current regular session is live.
    live_price = meta.get("regularMarketPrice")
    if live_price:
        last = df.index[-1]
        price = float(live_price)
        df.loc[last, "Close"] = price
        df.loc[last, "High"] = max(float(df.loc[last, "High"]), price)
        df.loc[last, "Low"] = min(float(df.loc[last, "Low"]), price)
    return df, meta


def fetch_today_5m_intraday_metrics(ticker: str, market: Optional[str] = None) -> Optional[dict]:
    """Return metrics only when candles belong to today's market-local session."""
    market = market or ("IN" if ticker.endswith(".NS") else "US")
    try:
        result = _yahoo_chart_request(ticker, "5d", "5m")
        timestamps = result.get("timestamp") or []
        quote_list = result.get("indicators", {}).get("quote") or []
        if not timestamps or not quote_list:
            return None

        tz = _market_timezone(market)
        ts = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(tz)
        quote = quote_list[0]
        df = pd.DataFrame({
            "ts": ts,
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        }).dropna(subset=["Close", "High", "Low"])
        if df.empty:
            return None
        df["Volume"] = df["Volume"].fillna(0)

        today = datetime.now(tz).date()
        today_df = df[df["ts"].dt.date == today].copy()
        if len(today_df) < 3:
            return None

        typical = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
        volume = float(today_df["Volume"].sum())
        if volume <= 0:
            return None
        vwap = float((typical * today_df["Volume"]).sum() / volume)

        opening = today_df.iloc[:3]
        current = float(today_df["Close"].iloc[-1])
        close_3_ago = float(today_df["Close"].iloc[-3])
        pullback_pct = ((current - close_3_ago) / close_3_ago) * 100 if close_3_ago else -99
        recent = today_df.tail(6)

        return {
            "intraday_verified": True,
            "intraday_vwap": round(vwap, 2),
            "above_intraday_vwap": current >= vwap * 0.999,
            "below_intraday_vwap": current <= vwap * 1.001,
            "above_orh": current > float(opening["High"].max()),
            "below_orl": current < float(opening["Low"].min()),
            "pullback_pct_3bars": round(pullback_pct, 3),
            "is_not_dumping": pullback_pct >= -0.45,
            "is_not_bouncing": pullback_pct <= 0.45,
            "recent_5m_low": round(float(recent["Low"].min()), 2),
            "recent_5m_high": round(float(recent["High"].max()), 2),
            "last_5m_price": round(current, 2),
        }
    except Exception as exc:
        logger.debug("[5M] %s: %s", ticker, exc)
        return None


def fetch_market_trend(market: str) -> dict:
    ticker = "^NSEI" if market == "IN" else "^IXIC"
    name = "NIFTY 50" if market == "IN" else "NASDAQ"
    try:
        df, meta = fetch_daily_ohlcv_with_meta(ticker)
        current = float(meta.get("regularMarketPrice") or df["Close"].iloc[-1])
        previous = float(meta.get("chartPreviousClose") or df["Close"].iloc[-2])
        ema9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
        change = ((current - previous) / previous) * 100 if previous else 0.0
        if current > ema9 and change > 0.15:
            trend = "BULLISH"
        elif current < ema9 and change < -0.15:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"
        return {"index": name, "trend": trend, "change_pct": round(change, 2), "level": round(current, 2)}
    except Exception as exc:
        logger.warning("[INDEX] Could not fetch %s: %s", name, exc)
        return {"index": name, "trend": "NEUTRAL", "change_pct": 0.0, "level": 0.0}


def fetch_free_news(ticker: str, market: str) -> List[str]:
    clean = ticker.replace(".NS", "")
    query = f"{clean} stock NSE" if market == "IN" else f"{clean} stock"
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "+when:2d&hl=en-IN&gl=IN&ceid=IN:en"
    )
    try:
        response = requests.get(url, headers=HEADERS, timeout=6)
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        return [entry.title for entry in feed.entries[:3]]
    except Exception:
        return []


def compute_rsi_14(series: pd.Series) -> float:
    delta = series.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    last_loss = float(losses.iloc[-1])
    if last_loss == 0:
        return 100.0
    rs = float(gains.iloc[-1]) / last_loss
    return round(100 - (100 / (1 + rs)), 1)


def compute_single_stock_metrics(
    ticker: str, market: str, market_trend_dir: str = "NEUTRAL"
) -> Optional[Dict]:
    try:
        df, meta = fetch_daily_ohlcv_with_meta(ticker)
        if len(df) < 25:
            return None

        clean = ticker.replace(".NS", "")
        price = float(meta.get("regularMarketPrice") or df["Close"].iloc[-1])
        previous_close = float(meta.get("chartPreviousClose") or df["Close"].iloc[-2])
        current_open = float(df["Open"].iloc[-1] or previous_close)
        if min(price, previous_close, current_open) <= 0:
            return None

        pdh = float(df["High"].iloc[-2])
        pdl = float(df["Low"].iloc[-2])
        day_change = (price - previous_close) / previous_close * 100
        momentum = (price - current_open) / current_open * 100
        pdh_breakout = price > pdh
        pdl_breakdown = price < pdl

        day_fraction = _get_market_day_fraction(market)
        average_daily_volume = float(df["Volume"].iloc[-15:-1].mean())
        current_volume = float(meta.get("regularMarketVolume") or df["Volume"].iloc[-1])
        expected_volume = average_daily_volume * day_fraction
        rvol = current_volume / expected_volume if expected_volume > 0 else 0.0

        # This is a multi-day volume-weighted reference, NOT today's VWAP.
        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        vol5 = float(df["Volume"].tail(5).sum())
        daily_reference = (
            float((typical.tail(5) * df["Volume"].tail(5)).sum() / vol5)
            if vol5 > 0 else price
        )

        rsi = compute_rsi_14(df["Close"])
        ema9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
        ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema_bullish = ema9 > ema20

        support = float(df["Low"].iloc[-15:-1].min())
        resistance = float(df["High"].iloc[-41:-1].max())
        near_resistance = float(df["High"].iloc[-15:-1].max())

        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.tail(14).mean())
        atr_pct = atr / price * 100

        projected_volume = current_volume / max(day_fraction, 0.12)
        turnover = price * projected_volume / (1e7 if market == "IN" else 1e6)
        liquidity_threshold = MIN_TURNOVER_CRORE_IN if market == "IN" else MIN_TURNOVER_MILLION_US
        liquidity_ok = turnover >= liquidity_threshold

        # Daily technical ranking: 0-100. It is not a probability.
        bull = 0
        bear = 0
        if rvol >= 1.8:
            bull += 20; bear += 20
        elif rvol >= MIN_INTRADAY_RVOL:
            bull += 15; bear += 15
        elif rvol >= 0.8:
            bull += 9; bear += 9

        if atr_pct >= 0.7:
            bull += 5; bear += 5
        if liquidity_ok:
            bull += 8; bear += 8
        else:
            bull -= 7; bear -= 7

        if day_change >= 0.25 and momentum >= 0.10:
            bull += 13
        elif day_change < -0.15:
            bull -= 12
        if day_change <= -0.25 and momentum <= -0.10:
            bear += 13
        elif day_change > 0.15:
            bear -= 12

        if price >= daily_reference:
            bull += 5
        else:
            bear += 5
        if ema_bullish:
            bull += 12
        else:
            bear += 12
        if 48 <= rsi <= 72:
            bull += 10
        if 28 <= rsi <= 52:
            bear += 10
        if pdh_breakout:
            bull += 12
        if pdl_breakdown:
            bear += 12
        if market_trend_dir == "BULLISH":
            bull += 4
        elif market_trend_dir == "BEARISH":
            bear += 4

        bias = "BUY" if bull >= bear else "SHORT"
        score = max(bull, bear)
        overextended = (
            abs(day_change) > (4.2 if clean in CIRCUIT_PRONE_TICKERS else 6.0)
            or rsi > 78 or rsi < 22
        )
        if overextended:
            score -= 20

        return {
            "raw_ticker": ticker,
            "ticker": clean,
            "price": round(price, 2),
            "rvol": round(rvol, 2),
            "momentum_pct": round(momentum, 2),
            "day_change_pct": round(day_change, 2),
            "vwap": round(daily_reference, 2),
            "daily_reference": round(daily_reference, 2),
            "above_vwap": price >= daily_reference,
            "intraday_verified": False,
            "rsi_14": rsi,
            "ema_9": round(ema9, 2),
            "ema_20": round(ema20, 2),
            "ema_bullish": ema_bullish,
            "pdh": round(pdh, 2),
            "pdl": round(pdl, 2),
            "pdh_breakout": pdh_breakout,
            "pdl_breakdown": pdl_breakdown,
            "support": round(support, 2),
            "resistance": round(resistance, 2),
            "near_resistance": round(near_resistance, 2),
            "is_overextended": overextended,
            "atr_val": round(atr, 2),
            "atr_pct": round(atr_pct, 2),
            "turnover_unit": round(turnover, 2),
            "liquidity_ok": liquidity_ok,
            "spread_quality": "LIQUIDITY_OK" if liquidity_ok else "LOW_TURNOVER",
            "bias": bias,
            "quant_score": max(0, min(95, int(score))),
        }
    except Exception as exc:
        logger.debug("[METRICS] %s failed: %s", ticker, exc)
        return None


def _position_size(price: float, stop_price: float, capital: float, max_risk: float) -> int:
    if price <= 0:
        return 0
    risk_per_share = abs(price - stop_price)
    if risk_per_share <= 0:
        return 0
    # Never force quantity to 1: that can breach the capital/risk budget.
    return max(0, min(int(capital // price), int(max_risk // risk_per_share)))


def _set_watch_status(item: dict, reason: str, score: Optional[int] = None) -> None:
    item["style"] = "WATCHLIST"
    item["direction"] = item.get("bias", "AVOID")
    item["setup_score"] = int(score if score is not None else item.get("quant_score", 0))
    item["win_prob"] = item["setup_score"]  # legacy frontend compatibility; NOT probability
    item["reason"] = reason
    item["is_red"] = item["setup_score"] < WATCHLIST_SCORE


def run_intraday_screener(
    market: str = "IN",
    model_name: str = "gemini-4-argon",
    top_n: int = 12,
) -> dict:
    started = time.time()
    logs: List[str] = []
    market = market.upper()
    if market not in WATCHLIST:
        market = "IN"

    tickers = list(dict.fromkeys(WATCHLIST[market]))
    currency = "₹" if market == "IN" else "$"
    capital = CAPITAL_INR if market == "IN" else 2000
    max_risk = MAX_RISK_PER_TRADE_INR if market == "IN" else MAX_RISK_PER_TRADE_USD

    logs.append(f"[START] Scanning {len(tickers)} stocks ({market}); risk budget {currency}{max_risk}.")
    market_trend = fetch_market_trend(market)
    logs.append(
        f"[INDEX] {market_trend['index']} {market_trend['trend']} "
        f"({market_trend['change_pct']}%) at {market_trend['level']}."
    )

    stage1: List[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(compute_single_stock_metrics, ticker, market, market_trend["trend"]): ticker
            for ticker in tickers
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
                if result:
                    stage1.append(result)
            except Exception as exc:
                logs.append(f"[DATA] {ticker} skipped: {type(exc).__name__}")

    stage2 = sorted(stage1, key=lambda x: x["quant_score"], reverse=True)[:MAX_STAGE2_CANDIDATES]
    logs.append(f"[STAGE 1] {len(stage1)} stocks had usable daily data; verifying top {len(stage2)}.")

    # Fetch 5m data independently. A failed future does not abort the complete scan.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(fetch_today_5m_intraday_metrics, item["raw_ticker"], market): item
            for item in stage2
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                m5 = future.result()
            except Exception:
                m5 = None
            if not m5:
                item["intraday_verified"] = False
                item["intraday_status"] = "No verified current-session 5-minute data"
                continue

            item.update(m5)
            item["vwap"] = m5["intraday_vwap"]
            item["above_vwap"] = m5["above_intraday_vwap"]
            item["price"] = m5["last_5m_price"]
            item["intraday_status"] = "Verified"
            if item["bias"] == "BUY":
                if not m5["above_intraday_vwap"] or not m5["is_not_dumping"]:
                    item["quant_score"] = max(0, item["quant_score"] - 18)
                elif m5["above_orh"]:
                    item["quant_score"] = min(95, item["quant_score"] + 5)
            else:
                if not m5["below_intraday_vwap"] or not m5["is_not_bouncing"]:
                    item["quant_score"] = max(0, item["quant_score"] - 18)
                elif m5["below_orl"]:
                    item["quant_score"] = min(95, item["quant_score"] + 5)

    ranked = sorted(stage2, key=lambda x: x["quant_score"], reverse=True)[:max(1, top_n)]
    logs.append(
        "[RANKED] " + ", ".join(
            f"{x['ticker']}({x['quant_score']})" for x in ranked
        )
    )

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_free_news, x["ticker"], market): x for x in ranked}
        for future in as_completed(futures):
            try:
                futures[future]["headlines"] = future.result()
            except Exception:
                futures[future]["headlines"] = []

    ai_error = ""
    actual_model = model_name
    switch_notice = ""
    try:
        ai_map, actual_model, switch_notice = analyze_stocks_with_gemini(
            ranked, market_trend, logs=logs, model_name=model_name
        )
    except Exception as exc:
        ai_error = f"{type(exc).__name__}: {exc}"
        logs.append(f"[AI ERROR] {ai_error}")
        ai_map = {}

    intraday_picks: List[dict] = []
    delivery_picks: List[dict] = []
    watchlist: List[dict] = []
    avoid_list: List[dict] = []

    for item in ranked:
        ai = ai_map.get(item["ticker"])
        if ai:
            style = ai.trade_style
            direction = ai.direction
            score = int(getattr(ai, "setup_score", getattr(ai, "win_probability", item["quant_score"])))
            reason = ai.reason
        else:
            score = int(item["quant_score"])
            direction = item["bias"]
            style = "INTRADAY" if score >= MIN_EXECUTION_SCORE else "WATCHLIST"
            reason = "Rule-based technical ranking; AI verdict unavailable."

        score = max(0, min(95, score))
        price = float(item["price"])
        item["setup_score"] = score
        item["win_prob"] = score  # compatibility only; do not label this as probability in UI

        # Hard safety gates: no intraday trade without verified same-day 5m VWAP.
        hard_rejection = None
        if item["is_overextended"]:
            hard_rejection = "Overextended move or RSI extreme."
        elif not item["liquidity_ok"]:
            hard_rejection = "Turnover below the configured liquidity threshold."
        elif style == "INTRADAY" and not item.get("intraday_verified"):
            hard_rejection = "Intraday data/VWAP could not be verified for today's session."
        elif style == "INTRADAY" and direction == "BUY" and item.get("intraday_verified"):
            if not item["above_intraday_vwap"] or not item["is_not_dumping"]:
                hard_rejection = "BUY setup failed the current-session VWAP/pullback check."
        elif style == "INTRADAY" and direction == "SHORT" and item.get("intraday_verified"):
            if not item["below_intraday_vwap"] or not item["is_not_bouncing"]:
                hard_rejection = "SHORT setup failed the current-session VWAP/bounce check."
        elif style == "DELIVERY_SWING" and direction != "BUY":
            hard_rejection = "Delivery swing is restricted to BUY direction."

        if hard_rejection:
            _set_watch_status(item, hard_rejection, score)
            watchlist.append(item)
            continue

        # A sub-75 score remains visible as a watchlist idea, never a trade.
        if score < MIN_EXECUTION_SCORE or style == "AVOID" or direction == "AVOID":
            _set_watch_status(item, reason or "Setup does not meet execution score.", score)
            (watchlist if score >= WATCHLIST_SCORE else avoid_list).append(item)
            continue

        if style not in ("INTRADAY", "DELIVERY_SWING"):
            _set_watch_status(item, "AI returned an unsupported trade style.", score)
            watchlist.append(item)
            continue

        # Calculate trade levels. Do not permit quantity=1 to bypass risk limits.
        if style == "DELIVERY_SWING":
            raw_target = price + min(price * 0.035, max(price * 0.025, item["atr_val"] * 1.2))
            if item["resistance"] > price * 1.005 and not item["pdh_breakout"]:
                target = min(raw_target, item["resistance"] * 0.996)
            else:
                target = raw_target
            upside_pct = (target - price) / price * 100
            stop = price - max(price * 0.011, (target - price) * 0.5)
            if upside_pct < 1.8:
                _set_watch_status(item, "Nearby resistance leaves insufficient estimated swing upside.", score)
                watchlist.append(item)
                continue
        else:
            stop_distance = min(price * 0.008, max(price * 0.005, item["atr_val"] * 0.35))
            target_distance = stop_distance * 2.0
            if direction == "SHORT":
                stop, target = price + stop_distance, price - target_distance
            else:
                stop, target = price - stop_distance, price + target_distance
                if item["near_resistance"] > price * 1.003 and not item["pdh_breakout"]:
                    target = min(target, item["near_resistance"] * 0.998)
                if (target - price) / price * 100 < 0.75:
                    _set_watch_status(item, "Nearby resistance does not leave enough intraday reward.", score)
                    watchlist.append(item)
                    continue

        stop, target = round(stop, 2), round(target, 2)
        qty = _position_size(price, stop, capital, max_risk)
        if qty < 1:
            _set_watch_status(
                item,
                "No valid quantity fits both the capital and per-trade risk limits.",
                score,
            )
            watchlist.append(item)
            continue

        # Existing charge function estimates long-side charges; SHORT US/India charges differ.
        pnl = calculate_groww_charges(price, target, qty, style)
        item.update({
            "style": style,
            "direction": direction,
            "setup_score": score,
            "win_prob": score,
            "reason": reason,
            "target_price": target,
            "sl_price": stop,
            **pnl,
        })

        minimum_net = 180 if market == "IN" else 12
        if item["net_profit"] < minimum_net:
            _set_watch_status(item, "Estimated net reward after charges is below the configured minimum.", score)
            watchlist.append(item)
        elif style == "INTRADAY":
            intraday_picks.append(item)
        else:
            delivery_picks.append(item)

    elapsed = round(time.time() - started, 2)
    logs.append(
        f"[DONE] {elapsed}s | Intraday {len(intraday_picks)} | Delivery {len(delivery_picks)} "
        f"| Watchlist {len(watchlist)} | Avoid {len(avoid_list)}."
    )

    # Preserve the legacy response keys expected by existing frontends.
    return {
        "intraday": intraday_picks,
        "delivery": delivery_picks,
        "watchlist": watchlist,
        "others": watchlist + avoid_list,
        "capital": capital,
        "currency": currency,
        "market_trend": market_trend,
        "model_used": actual_model,
        "switch_notice": switch_notice,
        "ai_error": ai_error,
        "logs": logs,
        "score_label": "Technical setup score (not win probability)",
    }


def handle_emergency_chat(question: str, market: str, model_name: str) -> dict:
    upper_question = question.upper()
    live_context = {"market": market}
    all_tickers = list(dict.fromkeys(WATCHLIST["IN"] + WATCHLIST["US"]))

    for ticker in all_tickers:
        clean = ticker.replace(".NS", "")
        if re.search(r"\b" + re.escape(clean) + r"\b", upper_question):
            try:
                stock_market = "IN" if ticker.endswith(".NS") else "US"
                metrics = compute_single_stock_metrics(ticker, stock_market)
                if metrics:
                    intraday = fetch_today_5m_intraday_metrics(ticker, stock_market)
                    if intraday:
                        metrics.update(intraday)
                        metrics["vwap"] = intraday["intraday_vwap"]
                    live_context[clean] = metrics
            except Exception as exc:
                logger.warning("[CHAT] Could not fetch %s: %s", clean, exc)

    return ask_emergency_trade_advisor(question, live_context, model_name=model_name)
