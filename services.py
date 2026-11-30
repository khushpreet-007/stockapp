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

CAPITAL_INR = 50000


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

        # Energy, Power & Utilities
        "ONGC.NS", "IOC.NS", "BPCL.NS", "POWERGRID.NS",
        "NTPC.NS", "TATAPOWER.NS", "ADANIPOWER.NS",
        "JSWENERGY.NS", "GAIL.NS", "PETRONET.NS",

        # Infrastructure, Construction & Capital Goods
        "ADANIPORTS.NS", "ULTRACEMCO.NS", "GRASIM.NS",
        "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS",
        "JINDALSTEL.NS", "SIEMENS.NS", "ABB.NS",
        "CUMMINSIND.NS", "POLYCAB.NS",

        # FMCG & Consumer
        "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS",
        "TITAN.NS", "ASIANPAINT.NS", "PIDILITIND.NS",
        "TRENT.NS", "DMART.NS", "NYKAA.NS",

        # Telecom, Internet & New-Age
        "BHARTIARTL.NS", "ETERNAL.NS", "SWIGGY.NS",
        "PAYTM.NS", "INDUSTOWER.NS",

        # Chemicals & Specialty Materials
        "SRF.NS", "DEEPAKNTR.NS", "NAVINFLUOR.NS",
        "PIIND.NS", "ATUL.NS",

        # High-Momentum / Mid-Cap Candidates
        "PERSISTENT.NS", "DIXON.NS", "VOLTAS.NS",
        "CROMPTON.NS", "BSE.NS", "CDSL.NS",
        "MCX.NS", "POLICYBZR.NS", "RVNL.NS",
        "IRFC.NS", "IRCTC.NS", "SUZLON.NS",
    ],

    "US": [
        # Mega-Cap Technology
        "NVDA", "META", "GOOGL", "AAPL", "MSFT",
        "AMZN", "TSLA", "AMD", "NFLX", "AVGO",
        "ORCL", "CRM", "ADBE", "CSCO", "QCOM",

        # AI, Semiconductors & Infrastructure
        "PLTR", "ARM", "MU", "SMCI", "ANET",
        "TSM", "ASML", "INTC", "MRVL", "SNPS",
        "CDNS", "AMAT", "LRCX", "KLAC",

        # Cloud & Software
        "NOW", "PANW", "CRWD", "SNOW", "DDOG",
        "NET", "MDB", "SHOP", "UBER", "APP",

        # Financials
        "JPM", "BAC", "GS", "MS", "V",
        "MA", "AXP", "COIN", "HOOD",

        # Consumer & Retail
        "WMT", "COST", "HD", "MCD", "NKE",
        "DIS", "ABNB", "BKNG", "SBUX",

        # Healthcare & Pharma
        "LLY", "NVO", "JNJ", "ABBV", "MRK",
        "UNH", "ISRG", "AMGN",

        # Energy & Industrials
        "XOM", "CVX", "CAT", "GE", "GEV",
        "BA", "RTX", "LMT", "DE", "ETN",

        # High-Momentum / Growth
        "PLTR", "MSTR", "RBLX", "HOOD", "IONQ",
        "RKLB", "ASTS", "SOFI", "RIVN", "LCID",
    ],
}


SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
})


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


def fetch_ohlcv_direct(ticker: str) -> pd.DataFrame:
    url = "https://query2.finance.yahoo.com/v8/finance/chart/" + ticker + "?range=2mo&interval=1d"
    resp = SESSION.get(url, timeout=8)
    resp.raise_for_status()
    quote = resp.json()["chart"]["result"][0]["indicators"]["quote"][0]
    return pd.DataFrame({
        "Open": quote["open"],
        "High": quote["high"],
        "Low": quote["low"],
        "Close": quote["close"],
        "Volume": quote["volume"],
    }).dropna()


def fetch_market_trend(market: str) -> dict:
    idx_ticker = "^NSEI" if market == "IN" else "^IXIC"
    idx_name = "NIFTY 50" if market == "IN" else "NASDAQ"
    try:
        df = fetch_ohlcv_direct(idx_ticker)
        curr = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2])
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
        resp = SESSION.get(rss_url, timeout=5)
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


def compute_single_stock_metrics(ticker: str, market: str) -> Optional[Dict]:
    df = fetch_ohlcv_direct(ticker)
    if len(df) < 22:
        return None

    curr_open = float(df["Open"].iloc[-1])
    curr_price = float(df["Close"].iloc[-1])
    pdh = float(df["High"].iloc[-2])
    pdl = float(df["Low"].iloc[-2])
    pdh_breakout = curr_price > pdh
    pdl_breakdown = curr_price < pdl
    momentum_pct = ((curr_price - curr_open) / curr_open) * 100

    avg_vol = float(df["Volume"].iloc[-15:-1].mean())
    curr_vol = float(df["Volume"].iloc[-1])
    rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    vol_5d = df["Volume"].tail(5).sum()
    vwap = float((typical_price * df["Volume"]).tail(5).sum() / vol_5d) if vol_5d > 0 else curr_price
    above_vwap = curr_price > vwap

    rsi_14 = compute_rsi_14(df["Close"])
    ema_9 = float(df["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
    ema_20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema_bullish = ema_9 > ema_20

    support = float(df["Low"].iloc[-11:-1].min())
    resistance = float(df["High"].iloc[-11:-1].max())

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr_val = float(tr.tail(14).mean())
    atr_pct = (atr_val / curr_price) * 100

    turnover_cr = (curr_price * curr_vol) / 1e7 if market == "IN" else (curr_price * curr_vol) / 1e6
    spread_quality = "NARROW" if turnover_cr >= 25 else "WIDE"

    score = 0
    if rvol >= 2.0:
        score += 25
    elif rvol >= 1.5:
        score += 18
    elif rvol >= 1.1:
        score += 8
    if above_vwap:
        score += 15
    if ema_bullish:
        score += 15
    if 50 <= rsi_14 <= 70:
        score += 15
    if pdh_breakout:
        score += 12
    if momentum_pct > 0.3:
        score += 8
    if atr_pct >= 1.8:
        score += 5
    if spread_quality == "NARROW":
        score += 5

    return {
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
        "quant_score": min(95, score),
    }


def run_intraday_screener(
    market: str = "IN",
    model_name: str = "gemini-4-argon",
    top_n: int = 12,
) -> dict:
    start_ts = time.time()
    logs: List[str] = []

    tickers = WATCHLIST.get(market, WATCHLIST["IN"])
    currency = "₹" if market == "IN" else "$"
    capital = CAPITAL_INR if market == "IN" else 2000

    init_msg = "[START] Scanning %d stocks for market='%s' with requested model='%s'." % (
        len(tickers),
        market,
        model_name,
    )
    logger.info(init_msg)
    logs.append(init_msg)

    market_trend = fetch_market_trend(market)
    trend_msg = "[INDEX] %s is %s (%s%%) at %s." % (
        market_trend["index"],
        market_trend["trend"],
        market_trend["change_pct"],
        market_trend["level"],
    )
    logger.info(trend_msg)
    logs.append(trend_msg)

    quant_list = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        future_to_ticker = {
            pool.submit(compute_single_stock_metrics, ticker, market): ticker
            for ticker in tickers
        }
        for fut in as_completed(future_to_ticker):
            tkr = future_to_ticker[fut]
            try:
                metrics = fut.result()
                if metrics:
                    quant_list.append(metrics)
            except Exception as e:
                err_m = "[DATA] Skipped %s (%s)" % (tkr, type(e).__name__)
                logger.warning(err_m)
                logs.append(err_m)

    quant_list = sorted(quant_list, key=lambda x: x["quant_score"], reverse=True)[:top_n]
    top_tickers_str = ", ".join(
        ["%s(%s)" % (x["ticker"], x["quant_score"]) for x in quant_list]
    )
    q_msg = "[QUANT] Top %d stocks ranked by 12 parameters: %s" % (
        len(quant_list),
        top_tickers_str,
    )
    logger.info(q_msg)
    logs.append(q_msg)

    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {
            pool.submit(fetch_free_news, item["ticker"], market): item
            for item in quant_list
        }
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            try:
                item["headlines"] = fut.result()
            except Exception:
                item["headlines"] = []

    logs.append(
        "[NEWS] Fetched 24-48h Google RSS headlines for top %d candidates." % len(quant_list)
    )

    ai_error = ""
    switch_notice = ""
    actual_model = model_name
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
            style, direction, win_prob, reason = (
                ai.trade_style,
                ai.direction,
                ai.win_probability,
                ai.reason,
            )
        else:
            if item["quant_score"] >= 75 and item["rvol"] >= 1.5:
                style, direction, win_prob = (
                    "INTRADAY",
                    ("BUY" if item["above_vwap"] else "SHORT"),
                    item["quant_score"],
                )
            elif item["quant_score"] >= 75 and item["ema_bullish"] and 50 <= item["rsi_14"] <= 70:
                style, direction, win_prob = "DELIVERY_SWING", "BUY", item["quant_score"]
            else:
                style, direction, win_prob = "AVOID", "AVOID", min(55, item["quant_score"])
            reason = item["headlines"][0] if item["headlines"] else "Quantitative technical score"

        if style == "DELIVERY_SWING" and direction != "BUY":
            style = "AVOID"

        price = item["price"]
        qty = max(1, int(capital // price))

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
            "style": style,
            "direction": direction,
            "win_prob": win_prob,
            "reason": reason,
            "target_price": target_price,
            "sl_price": sl_price,
            **pnl,
        })

        if win_prob >= 75 and style == "INTRADAY" and direction in ("BUY", "SHORT") and item["net_profit"] > 0:
            intraday_picks.append(item)
        elif win_prob >= 75 and style == "DELIVERY_SWING" and direction == "BUY" and item["net_profit"] > 0:
            delivery_picks.append(item)
        else:
            item["is_red"] = win_prob <= 55
            avoid_list.append(item)

    elapsed = round(time.time() - start_ts, 2)
    fin_msg = (
        "[DONE] Scan finished in %ss (model='%s') | Intraday(>=75%%): %d | Delivery(>=75%%): %d | Avoid/Wait: %d"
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

    all_tickers = WATCHLIST["IN"] + WATCHLIST["US"]
    for t in all_tickers:
        clean = t.replace(".NS", "")
        pattern = r"\b" + re.escape(clean) + r"\b"
        if re.search(pattern, upper_q):
            try:
                mkt = "IN" if t.endswith(".NS") else "US"
                live_context[clean] = compute_single_stock_metrics(t, mkt)
                logger.info("[CHAT] Attached live technicals for %s", clean)
            except Exception:
                pass

    return ask_emergency_trade_advisor(question, live_context, model_name=model_name)