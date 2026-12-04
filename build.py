#!/usr/bin/env python3
"""Daily trading dashboard builder.

Pulls Yahoo Finance data, computes analytics for the core markets
(BTC, gold, MNQ/NQ, ES), scans a universe for the day's wild cards,
and writes a single self-contained index.html (data embedded as JSON).

Run:  python3 build.py            -> writes ./index.html
"""
import re, json, math, time, datetime as dt, urllib.request, urllib.parse
from zoneinfo import ZoneInfo
from pathlib import Path

import news
import bots

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
ET = ZoneInfo("America/New_York")
SYD = ZoneInfo("Australia/Sydney")
HERE = Path(__file__).resolve().parent

CORE = [  # (yahoo symbol, display, kind, point value per contract for $ risk)
    ("BTC-USD", "Bitcoin", "crypto", None),
    ("GC=F", "Gold (GC/MGC)", "future", 10.0),     # MGC = $10/pt
    ("NQ=F", "Nasdaq (MNQ)", "future", 2.0),       # MNQ = $2/pt
    ("ES=F", "S&P 500 (ES)", "future", 50.0),      # ES = $50/pt
]
MACRO = [("^VIX", "VIX"), ("DX-Y.NYB", "Dollar index"), ("^TNX", "US 10Y yield"),
         ("CL=F", "Crude oil"), ("ETH-USD", "Ethereum")]

# Wild-card universe: liquid crypto (BTC is a core market). Yahoo symbol -> display name.
COINS = {"ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP", "BNB": "BNB", "DOGE": "Dogecoin", "ADA": "Cardano",
         "AVAX": "Avalanche", "LINK": "Chainlink", "TRX": "Tron", "TON11419": "Toncoin", "DOT": "Polkadot",
         "LTC": "Litecoin", "BCH": "Bitcoin Cash", "NEAR": "Near", "UNI7083": "Uniswap", "APT21794": "Aptos",
         "SUI20947": "Sui", "PEPE24478": "Pepe", "SHIB": "Shiba Inu", "XLM": "Stellar", "HBAR": "Hedera",
         "ATOM": "Cosmos", "FIL": "Filecoin", "ICP": "Internet Computer", "ARB11841": "Arbitrum", "OP": "Optimism",
         "INJ": "Injective", "RENDER": "Render", "AAVE": "Aave", "ETC": "Ethereum Classic", "HYPE32196": "Hyperliquid",
         "TAO22974": "Bittensor", "WIF": "dogwifhat", "ENA": "Ethena", "ONDO": "Ondo"}
UNIVERSE = [f"{k}-USD" for k in COINS]
NAMES = {f"{k}-USD": v for k, v in COINS.items()}


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def chart(sym, rng="1y", interval="1d"):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={rng}&interval={interval}"
    r = get(u)["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
    df = df.dropna(subset=["close"])
    return df, r["meta"]


def screener(scr, n=25):
    u = f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds={scr}&count={n}"
    try:
        return get(u)["finance"]["result"][0]["quotes"]
    except Exception:
        return []


# ---------- indicators ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def r(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def pct(a, b): return (a / b - 1) * 100 if b else None


def daily_stats(df, nd=2):
    c = df.close
    last = c.iloc[-1]
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    a = atr(df)
    rs = rsi(c)
    ret = np.log(c).diff()
    rv20 = ret.tail(20).std() * math.sqrt(365 if df.index.dayofweek.max() >= 5 else 252) * 100
    rv_rank = (ret.rolling(20).std().dropna().rank(pct=True).iloc[-1]) * 100
    bbw = (c.rolling(20).std() * 4 / c.rolling(20).mean())
    bbw_rank = bbw.dropna().tail(120).rank(pct=True).iloc[-1] * 100
    hi20, lo20 = df.high.iloc[-21:-1].max(), df.low.iloc[-21:-1].min()
    hi52, lo52 = df.high.tail(252).max(), df.low.tail(252).min()
    prev = df.iloc[-2]
    # trend score -3..+3
    score = sum([last > e20.iloc[-1], last > e50.iloc[-1], last > e200.iloc[-1]]) * 2 - 3
    slope = pct(e20.iloc[-1], e20.iloc[-6])
    if score >= 3 and slope > 0: regime = "Uptrend"
    elif score <= -3 and slope < 0: regime = "Downtrend"
    elif bbw_rank < 20: regime = "Coiling"
    else: regime = "Range / mixed"
    return {
        "last": r(last, nd), "chg1d": r(pct(last, c.iloc[-2])), "chg5d": r(pct(last, c.iloc[-6])),
        "chg1m": r(pct(last, c.iloc[-22])), "chgYTD": r(pct(last, c[c.index.year == c.index[-1].year].iloc[0])),
        "ema20": r(e20.iloc[-1], nd), "ema50": r(e50.iloc[-1], nd), "ema200": r(e200.iloc[-1], nd),
        "atr": r(a.iloc[-1], nd), "atrPct": r(a.iloc[-1] / last * 100), "rsi": r(rs.iloc[-1], 1),
        "rv20": r(rv20, 1), "rvRank": r(rv_rank, 0), "bbwRank": r(bbw_rank, 0),
        "hi20": r(hi20, nd), "lo20": r(lo20, nd), "hi52": r(hi52, nd), "lo52": r(lo52, nd),
        "pdh": r(prev.high, nd), "pdl": r(prev.low, nd), "pdc": r(prev.close, nd),
        "wkHi": r(df.high.iloc[-6:-1].max(), nd), "wkLo": r(df.low.iloc[-6:-1].min(), nd),
        "trendScore": int(score), "regime": regime, "ema20Slope": r(slope),
    }


def candles(df, n=120, nd=2):
    d = df.tail(n + 200)
    e20, e50 = ema(d.close, 20), ema(d.close, 50)
    d = d.assign(e20=e20, e50=e50).tail(n)
    return [[x.strftime("%Y-%m-%d"), r(o, nd), r(h, nd), r(l, nd), r(c, nd), r(a, nd), r(b, nd)]
            for x, o, h, l, c, a, b in zip(d.index, d.open, d.high, d.low, d.close, d.e20, d.e50)]


# ---------- crypto picks: trend continuation + news catalysts ----------
def trend_read(df):
    """Daily trend state for one coin. dir = +1 up, -1 down, 0 none."""
    if len(df) < 80:
        return None
    c, h, l = df.close, df.high, df.low
    a = atr(df)
    e20s, e50s = ema(c, 20), ema(c, 50)
    e20, e50, A = e20s.iloc[-1], e50s.iloc[-1], a.iloc[-1]
    last, prev = df.iloc[-1], df.iloc[-2]
    slope = e20 - e20s.iloc[-6]
    rs = rsi(c).iloc[-1]
    hi20, lo20 = h.iloc[-21:-1].max(), l.iloc[-21:-1].min()
    d = 1 if (last.close > e20 > e50 and slope > 0) else -1 if (last.close < e20 < e50 and slope < 0) else 0
    move_atr = (last.close - prev.close) / a.iloc[-2]
    vol_ratio = last.volume / df.volume.iloc[-21:-1].mean() if df.volume.iloc[-21:-1].mean() else None
    score, notes = 0.0, []
    if d:
        sep = min(abs(e20 - e50) / A, 2.0)
        near = (hi20 - last.close) / A if d > 0 else (last.close - lo20) / A
        score += 1.5 + sep
        notes.append(f"{'Up' if d > 0 else 'Down'}trend: price {'above' if d > 0 else 'below'} a {'rising' if d > 0 else 'falling'} EMA 20, which is {'above' if d > 0 else 'below'} EMA 50.")
        if near <= 1.0:
            score += 1.0
            notes.append(f"Within {max(near, 0):.1f} ATR of its 20-day {'high' if d > 0 else 'low'} ({hi20 if d > 0 else lo20:.4g}): breakout zone.")
        if move_atr * d > 0.5:
            score += min(move_atr * d, 2.0) * 0.6
            notes.append(f"Moved {move_atr:+.1f} ATR today with the trend" + (f" on {vol_ratio:.1f}x average volume." if vol_ratio else "."))
        if (d > 0 and rs > 78) or (d < 0 and rs < 22):
            score -= 1.5
            notes.append(f"RSI {rs:.0f} is stretched, so chasing here is late: wait for a pullback.")
    else:
        if abs(move_atr) >= 1.5:
            notes.append(f"No clean trend, but moved {move_atr:+.1f} ATR today.")
    trig = None
    if d or abs(move_atr) >= 1.5:
        dd = d or (1 if move_atr > 0 else -1)
        level = max(prev.high, last.high) if dd > 0 else min(prev.low, last.low)
        trig = {"dir": "Long" if dd > 0 else "Short", "entry": r(level, 6), "stop": r(level - dd * A, 6),
                "target": r(level + dd * 2 * A, 6)}
    return {"dir": d, "trendScore": r(score), "notes": notes, "rsi": r(rs, 0), "moveAtr": r(move_atr),
            "chg": r(pct(last.close, prev.close)), "chg7d": r(pct(last.close, c.iloc[-8])),
            "volRatio": r(vol_ratio), "last": r(last.close, 6), "atr": r(A, 6), "atrPct": r(A / last.close * 100),
            "plan": trig, "spark": [r(x, 6) for x in c.tail(45)]}


def pick_coins(coin_rows, mentions, n=3):
    picks = []
    for row in coin_rows:
        heads = mentions.get(row["sym"], [])
        news_score = min(len(heads), 6) * 0.6
        total = row["trendScore"] + news_score
        kinds = []
        if row["dir"] and row["trendScore"] >= 2.5:
            kinds.append("Trend continuation")
        if len(heads) >= 2:
            kinds.append("News catalyst")
        if not kinds or not row["plan"]:
            continue
        picks.append({**row, "score": r(total), "kinds": kinds, "headlines": heads[:3], "newsCount": len(heads)})
    picks.sort(key=lambda x: -x["score"])
    return picks[:n]


OUT = HERE / "_site"
SITE = "https://jastellarski.github.io/trading-dashboard/"


def write_bots():
    b = bots.all_bots()
    OUT.mkdir(exist_ok=True)
    (OUT / "bots.json").write_text(json.dumps(b, separators=(",", ":"), default=float))
    for k, v in b["bots"].items():
        if k == "BTC":
            print(f"  bot BTC: {v['phase']}")
        else:
            c = v["current"]
            print(f"  bot {k} {c['date']}: {c['phase']} {c.get('bias') or ''} {c.get('reason', '')}")
            for e in c["events"]:
                print(f"      {e['et']} | {e['text']}")
    print(f"  alerts: {len(b.get('breaking', []))} breaking, {len(b.get('moves', []))} sharp moves")
    for n in b.get("breaking", []):
        print(f"    [{n['level']}] {n['title'][:100]} ({n['src']}, {n['outlets']} outlets)")
    for e in b["errors"]:
        print("  ! bots:", e)


def bots_only():
    """Fast update: keep the last full page, refresh only the bot trackers."""
    try:
        with urllib.request.urlopen(urllib.request.Request(SITE + "index.html", headers=UA), timeout=20) as r:
            page = r.read()
        assert b"__DATA__" not in page and len(page) > 10000
    except Exception as e:
        print(f"no live page to reuse ({e}); doing a full build")
        return main()
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_bytes(page)
    write_bots()
    print("bots-only update done")


def main():
    now_utc = dt.datetime.now(dt.timezone.utc)
    data = {"built": {"utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
                      "sydney": now_utc.astimezone(SYD).strftime("%a %d %b %Y, %H:%M AEDT"),
                      "et": now_utc.astimezone(ET).strftime("%a %d %b, %H:%M ET")},
            "core": [], "macro": [], "picks": [], "errors": []}

    for sym, name, kind, pv in CORE:
        try:
            df, meta = chart(sym, "2y", "1d")
            nd = 1 if sym in ("BTC-USD",) else 2
            st = daily_stats(df, nd)
            st.update({"sym": sym, "name": name, "kind": kind, "pointValue": pv,
                       "candles": candles(df, 120, nd), "asOf": df.index[-1].strftime("%Y-%m-%d")})
            if pv:
                st["atrUsd"] = r(st["atr"] * pv, 0)
            data["core"].append(st)
        except Exception as e:
            data["errors"].append(f"{sym}: {e}")

    for sym, name in MACRO:
        try:
            df, _ = chart(sym, "3mo", "1d")
            data["macro"].append({"sym": sym, "name": name, "last": r(df.close.iloc[-1]),
                                  "chg": r(pct(df.close.iloc[-1], df.close.iloc[-2])),
                                  "chg5d": r(pct(df.close.iloc[-1], df.close.iloc[-6]))})
        except Exception as e:
            data["errors"].append(f"{sym}: {e}")


    rows = []
    for s in UNIVERSE:
        try:
            df, meta = chart(s, "1y", "1d")
            res = trend_read(df)
            if res:
                tk = re.sub(r"\d+$", "", s.split("-")[0])
                res.update({"sym": tk, "binance": tk + "USDT", "name": NAMES.get(s, tk)})
                rows.append(res)
        except Exception as e:
            data["errors"].append(f"{s}: {e}")
        time.sleep(0.15)
    data["scanned"] = len(rows)

    print("news:")
    try:
        ranked, raw = news.collect(log=print)
        data["news"] = ranked[:10]
        data["newsCount"] = len(raw)
    except Exception as e:
        ranked, raw = [], []
        data["errors"].append(f"news: {e}")
    data["calendar"] = news.calendar(log=print)
    mentions = news.coin_mentions(raw, {row["sym"]: row["name"] for row in rows})
    data["picks"] = pick_coins(rows, mentions)

    html = (HERE / "template.html").read_text()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(html.replace("/*__DATA__*/null", blob))
    write_bots()
    print(f"built index.html: {len(data['core'])} core, {len(rows)} coins scanned, {len(data.get('news', []))} news shown "
          f"of {data.get('newsCount', 0)} headlines, {len(data['calendar'] or [])} calendar events, {len(data['errors'])} errors")
    for p in data["picks"]:
        print(f"  pick {p['sym']}: {p['kinds']} {p['plan']['dir']} score {p['score']} news {p['newsCount']}")
    for e_ in data["calendar"] or []:
        print(f"  cal {e_['sydney']} | {e_['title']} [{e_['impact']}] {e_['flag']}")
    for n_ in data.get("news", []):
        print(f"  news [{n_['score']}] {n_['title'][:90]} ({n_['src']})")
    for e in data["errors"]:
        print("  !", e)


if __name__ == "__main__":
    import sys
    bots_only() if sys.argv[1:] == ["bots"] else main()
