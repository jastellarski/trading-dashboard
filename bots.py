"""Trade trackers for the user's three bots, rebuilt from public price data.

MNQ_ORB60  : Nasdaq micro, 60-min opening range breakout (09:30-10:30 ET).
MGC_ASIA30 : Gold micro, 30-min Asia range breakout (20:00-20:30 ET).
BTC 4h     : long-only 4h trend breakout with trailing stop.

Each tracker replays today's bars through the rules and reports the phase
(upcoming, building range, order pending, in trade, won, lost, flat, cancelled,
skipped), the order levels, risk/reward in points and dollars, and a timestamped
event log. Prices are Yahoo Finance (CME futures run ~10 min delayed there), so
this mirrors what the bot should be doing; the broker is the source of truth.
"""
import json, time, math, urllib.request, urllib.parse
import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
ET, SYD = ZoneInfo("America/New_York"), ZoneInfo("Australia/Sydney")

# Days with no normal CME equity/metals session in the US daytime, or an early close.
SKIP_DAYS = {
    "2026-11-26": "Thanksgiving", "2026-11-27": "Half day (after Thanksgiving)",
    "2026-12-24": "Half day (Christmas Eve)", "2026-12-25": "Christmas",
    "2027-01-01": "New Year's Day", "2027-01-18": "MLK Day (early close)",
    "2027-02-15": "Presidents Day (early close)", "2027-03-26": "Good Friday",
    "2027-05-31": "Memorial Day (early close)", "2027-06-18": "Juneteenth (early close)",
    "2027-07-05": "Independence Day (early close)", "2027-09-06": "Labor Day (early close)",
    "2027-11-25": "Thanksgiving", "2027-11-26": "Half day (after Thanksgiving)",
    "2027-12-24": "Christmas Eve",
}

BOTS = {
    "MNQ": dict(name="MNQ 60-minute opening range breakout", code="MNQ_ORB60", sym="NQ=F", contract="MNQ",
                tick=0.25, pv=2.0, rng=("09:30", "10:30"), atr_win=("09:30", "16:00"), atr_min_bars=70,
                stop_mult=0.25, rr=3.0, cancel="13:00", flatten="15:55", cap=450.0,
                bias="gap", days=(0, 1, 2, 3, 4)),
    "MGC": dict(name="MGC 30-minute Asia range breakout", code="MGC_ASIA30", sym="GC=F", contract="MGC",
                tick=0.1, pv=10.0, rng=("20:00", "20:30"), atr_win=("20:00", "23:55"), atr_min_bars=40,
                stop_mult=0.3, rr=3.0, cancel="23:00", flatten="23:55", cap=None,
                bias="day", days=(6, 0, 1, 2, 3)),  # Sunday-Thursday evenings ET
}


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def bars(sym, rng, interval):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={rng}&interval={interval}"
    r = get(u)["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
    df.index = df.index.tz_convert(ET)
    return df


def T(d, hhmm):
    h, m = map(int, hhmm.split(":"))
    return dt.datetime.combine(d, dt.time(h, m), ET)


def fmt_t(t):
    t = pd.Timestamp(t)
    return {"et": t.tz_convert(ET).strftime("%a %-I:%M%p ET").replace("AM", "am").replace("PM", "pm"),
            "syd": t.tz_convert(SYD).strftime("%a %-I:%M%p").replace("AM", "am").replace("PM", "pm"),
            "iso": t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}


def rnd(x, tick):
    return None if x is None else round(round(x / tick) * tick, 4)


def window(df, d, a, b):
    s, e = T(d, a), T(d, b)
    return df[(df.index >= s) & (df.index < e)]


def session_dates(cfg, now):
    """Current-or-next session date, and the session before it."""
    end = lambda d: T(d, cfg["flatten"]) + dt.timedelta(minutes=5)
    cur = now.date()
    while cur.weekday() not in cfg["days"] or now >= end(cur):
        cur += dt.timedelta(days=1)
    prev = cur - dt.timedelta(days=1)
    while prev.weekday() not in cfg["days"]:
        prev -= dt.timedelta(days=1)
    return cur, prev


def atr_ranges(df5, cfg, before):
    """Average high-low of the bot's window over the 14 sessions before `before`."""
    rows = []
    for d in sorted(set(df5.index.date)):
        if d >= before:
            continue
        w = window(df5, d, *cfg["atr_win"])
        if len(w) >= cfg["atr_min_bars"]:
            rows.append(w.high.max() - w.low.min())
    return (sum(rows[-14:]) / len(rows[-14:])) if len(rows) >= 5 else None


def day_bias(df, cfg, d):
    """Direction for the session on date d, with the reason."""
    if cfg["bias"] == "gap":
        prev = d - dt.timedelta(days=1)
        for _ in range(7):
            w = window(df, prev, "09:30", "16:00")
            if len(w) > 100:
                break
            prev -= dt.timedelta(days=1)
        else:
            return None, None, "No prior cash close in the data", None
        pclose = w.close.iloc[-1]
        o = window(df, d, "09:30", "09:31")
        if not len(o):
            return None, pclose, None, None
        op = o.open.iloc[0]
        if op == pclose:
            return 0, pclose, f"Opened flat at {op:,.2f}: no gap, no trade", op
        side = 1 if op > pclose else -1
        return side, pclose, (f"Opened {op:,.2f}, {'above' if side > 0 else 'below'} the prior close "
                              f"{pclose:,.2f} ({op - pclose:+,.2f}): {'longs' if side > 0 else 'shorts'} only"), op
    # gold: direction of the most recent US day session (09:30-16:00 ET) on or before d
    x = d
    for _ in range(7):
        w = window(df, x, "09:30", "16:00")
        if len(w) > 100 and T(x, "16:00") <= T(d, cfg["rng"][0]):
            o, c = w.open.iloc[0], w.close.iloc[-1]
            side = 1 if c > o else -1 if c < o else 0
            why = (f"US day session {x:%a} went {o:,.1f} → {c:,.1f} ({c - o:+,.1f}): "
                   f"{'longs' if side > 0 else 'shorts' if side < 0 else 'no trade'} only")
            return side, o, why, c
        x -= dt.timedelta(days=1)
    return None, None, "US day session not in the data yet", None


def track(cfg, df1, df5, d, now):
    df1 = df1[df1.index < now]
    out = {"date": str(d), "phase": "upcoming", "events": [], "contract": cfg["contract"], "rr": cfg["rr"],
           "pointValue": cfg["pv"], "cap": cfg["cap"]}
    ev = lambda t, text: out["events"].append({**fmt_t(t), "text": text})
    rs, re_ = T(d, cfg["rng"][0]), T(d, cfg["rng"][1])
    out["times"] = {k: fmt_t(T(d, v)) for k, v in
                    (("rangeStart", cfg["rng"][0]), ("rangeEnd", cfg["rng"][1]),
                     ("cancel", cfg["cancel"]), ("flatten", cfg["flatten"]))}
    a = atr_ranges(df5, cfg, d)
    if a:
        sp = cfg["stop_mult"] * a
        out.update(atr=round(a, 2), stopPts=rnd(sp, cfg["tick"]), riskUsd=round(sp * cfg["pv"], 0),
                   targetPts=rnd(sp * cfg["rr"], cfg["tick"]), rewardUsd=round(sp * cfg["rr"] * cfg["pv"], 0))
    if str(d) in SKIP_DAYS and cfg["bias"] == "gap":
        out.update(phase="skipped", reason=SKIP_DAYS[str(d)] + ": the bot skips this session")
        return out
    if not a:
        out.update(phase="skipped", reason="Not enough history to size the stop")
        return out
    if cfg["cap"] and out["riskUsd"] > cfg["cap"]:
        out["capNote"] = f"1 {cfg['contract']} would risk ${out['riskUsd']:,.0f}, over your ${cfg['cap']:,.0f} cap"

    side, ref, why, ref2 = day_bias(df1, cfg, d)
    out["last"] = round(df1.close.iloc[-1], 2)
    out["dataAsOf"] = fmt_t(df1.index[-1])
    if cfg["bias"] == "gap" and ref is not None and side is None:
        out["lean"] = "Long" if out["last"] > ref else "Short"
        out["leanWhy"] = f"Now {out['last']:,.2f} vs prior close {ref:,.2f} ({out['last'] - ref:+,.2f}); the 9:30 open decides"
    if now < rs:
        if side is not None:
            out["bias"] = {1: "Long", -1: "Short", 0: None}[side]
            out["biasWhy"] = why
        return out
    if side is None:
        out.update(phase="skipped", reason=why or "No data for this session (market closed?)")
        return out
    out["bias"] = {1: "Long", -1: "Short", 0: None}[side]
    out["biasWhy"] = why
    ev(rs, why)
    if side == 0:
        out.update(phase="skipped", reason=why)
        return out
    rng = df1[(df1.index >= rs) & (df1.index < re_)]
    if not len(rng):
        out.update(phase="skipped", reason="No bars in the range window (market closed?)")
        return out
    hi, lo = rng.high.max(), rng.low.min()
    out["range"] = {"hi": round(hi, 2), "lo": round(lo, 2), "size": round(hi - lo, 2), "final": now >= re_}
    if now < re_:
        out["phase"] = "range"
        return out
    tk = cfg["tick"]
    entry = rnd(hi + tk, tk) if side > 0 else rnd(lo - tk, tk)
    stop = rnd(entry - side * out["stopPts"], tk)
    target = rnd(entry + side * out["targetPts"], tk)
    out.update(entry=entry, stop=stop, target=target)
    ev(re_, f"Range set {lo:,.2f}–{hi:,.2f} ({hi - lo:,.2f} pts)")
    if cfg["cap"] and out["riskUsd"] > cfg["cap"]:
        out.update(phase="skipped", reason=out["capNote"] + ": session skipped")
        ev(re_, "Skipped: " + out["capNote"])
        return out
    ev(re_, f"{'Buy' if side > 0 else 'Sell'} stop at {entry:,.2f} · stop {stop:,.2f} · target {target:,.2f} · "
            f"risk ${out['riskUsd']:,.0f} for ${out['rewardUsd']:,.0f} (1 {cfg['contract']}, 1:{cfg['rr']:.0f})")
    out["phase"] = "pending"
    cancel_t, flat_t = T(d, cfg["cancel"]), T(d, cfg["flatten"])
    after = df1[(df1.index >= re_) & (df1.index < flat_t)]
    fill_i = None
    for i, (t, b) in enumerate(after.iterrows()):
        if t >= cancel_t:
            break
        if (side > 0 and b.high >= entry) or (side < 0 and b.low <= entry):
            fill_i = i
            break
    if fill_i is None:
        if now >= cancel_t:
            out["phase"] = "cancelled"
            ev(cancel_t, "Order cancelled: no breakout by the cancel time")
        return out
    ft = after.index[fill_i]
    out["fill"] = {**fmt_t(ft), "price": entry}
    out["phase"] = "open"
    ev(ft, f"Filled {'long' if side > 0 else 'short'} at {entry:,.2f}")
    for t, b in after.iloc[fill_i:].iterrows():
        hit_stop = (b.low <= stop) if side > 0 else (b.high >= stop)
        hit_tgt = (b.high >= target) if side > 0 else (b.low <= target)
        if hit_stop:  # if both in one bar, assume the stop came first
            out.update(phase="lost", exit={**fmt_t(t), "price": stop, "reason": "Stop"}, resultR=-1.0)
            ev(t, f"Stopped out at {stop:,.2f}: −1R (−${out['riskUsd']:,.0f})")
            break
        if hit_tgt:
            out.update(phase="won", exit={**fmt_t(t), "price": target, "reason": "Target"}, resultR=cfg["rr"])
            ev(t, f"Target hit at {target:,.2f}: +{cfg['rr']:.0f}R (+${out['rewardUsd']:,.0f})")
            break
    else:
        lastp = after.close.iloc[-1]
        r_ = side * (lastp - entry) / out["stopPts"]
        if now >= flat_t:
            out.update(phase="flat", exit={**fmt_t(after.index[-1]), "price": round(lastp, 2), "reason": "Flatten"},
                       resultR=round(r_, 2))
            ev(after.index[-1], f"Flattened at {lastp:,.2f}: {r_:+.2f}R (${r_ * out['riskUsd']:+,.0f})")
        else:
            out["openR"] = round(r_, 2)
            out["openUsd"] = round(r_ * out["riskUsd"], 0)
    if "resultR" in out:
        out["resultUsd"] = round(out["resultR"] * out["riskUsd"], 0)
    return out


def orb_bot(key, now=None):
    cfg = BOTS[key]
    now = now or dt.datetime.now(ET)
    df1 = bars(cfg["sym"], "7d", "1m")
    df5 = bars(cfg["sym"], "60d", "5m")
    cur, prev = session_dates(cfg, now)
    res = {"key": key, "name": cfg["name"], "code": cfg["code"], "contract": cfg["contract"],
           "rules": rules_text(cfg),
           "current": track(cfg, df1, df5, cur, now),
           "previous": track(cfg, df1, df5, prev, now)}
    return res


def rules_text(cfg):
    if cfg["bias"] == "gap":
        bias = "Bias: 9:30 open vs prior 4:00pm close (gap direction only)"
    else:
        bias = "Bias: direction of the US day session (9:30–4:00 ET open → close)"
    return [bias, f"Range {cfg['rng'][0]}–{cfg['rng'][1]} ET; stop-entry 1 tick beyond it",
            f"Stop {cfg['stop_mult']} × 14-session average range of the {cfg['atr_win'][0]}–{cfg['atr_win'][1]} window; target {cfg['rr']:.0f}R",
            f"Cancel unfilled at {cfg['cancel']} ET; flatten at {cfg['flatten']} ET; 1 {cfg['contract']}" +
            (f"; skip if risk > ${cfg['cap']:,.0f}" if cfg["cap"] else "")]


# ---------- BTC 4h trend bot replay ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def btc_bot():
    """Replays the 4h rules: entry on close > prior 20-candle high and > EMA200;
    stop = max(entry - 2 ATR, 10-candle low), trailed up each candle; exit when price hits the stop."""
    u = "https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD?range=730d&interval=1h"
    r = get(u)["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
    live = float(df.close.iloc[-1])
    h4 = df.resample("4h", origin="epoch").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h4 = h4.iloc[:-1]  # closed candles only
    e200, A = ema(h4.close, 200), atr(h4)
    hi20 = h4.high.shift(1).rolling(20).max()
    lo10 = h4.low.rolling(10).min()
    pos, trades = None, []
    for i in range(220, len(h4)):
        t, b = h4.index[i], h4.iloc[i]
        if pos:
            if b.low <= pos["stop"]:
                px = min(pos["stop"], b.open)
                trades.append({**pos, "exitT": t, "exit": px, "R": (px - pos["entry"]) / pos["risk"]})
                pos = None
            else:
                pos["stop"] = max(pos["stop"], b.close - 2 * A.iloc[i], lo10.iloc[i])
                continue
        if pos is None and b.close > hi20.iloc[i] and b.close > e200.iloc[i]:
            st = max(b.close - 2 * A.iloc[i], lo10.iloc[i])
            if st < b.close:
                pos = {"entryT": t + pd.Timedelta(hours=4), "entry": b.close, "stop": st, "risk": b.close - st, "init": st}
    last = h4.iloc[-1]
    out = {"name": "BTC 4-hour trend breakout", "code": "BTC_TREND_4H", "live": round(live, 0),
           "candle": fmt_t(h4.index[-1] + pd.Timedelta(hours=4)), "close": round(last.close, 0),
           "hi20": round(hi20.iloc[-1], 0), "ema200": round(e200.iloc[-1], 0), "atr": round(A.iloc[-1], 0),
           "aboveEma": bool(last.close > e200.iloc[-1]),
           "trigger": round(max(hi20.iloc[-1], e200.iloc[-1]), 0),
           "rules": ["Long only, 4-hour candles", "Entry: close above the prior 20-candle high and above EMA 200",
                     "Stop: max(entry − 2 × ATR14, 10-candle low), trailed up every candle; no fixed target",
                     "Risk 1% of the account per trade"]}
    next_close = h4.index[-1] + pd.Timedelta(hours=8)
    out["nextCandle"] = fmt_t(next_close)
    if pos:
        r_ = (live - pos["entry"]) / pos["risk"]
        out.update(phase="open", entry=round(pos["entry"], 0), stop=round(pos["stop"], 0), initStop=round(pos["init"], 0),
                   since=fmt_t(pos["entryT"]), openR=round(r_, 2),
                   lockedR=round((pos["stop"] - pos["entry"]) / pos["risk"], 2))
    else:
        out.update(phase="flat", distPct=round((out["trigger"] / live - 1) * 100, 1))
    out["recent"] = [{"in": fmt_t(x["entryT"]), "out": fmt_t(x["exitT"]), "entry": round(x["entry"], 0),
                      "exit": round(x["exit"], 0), "R": round(x["R"], 2)} for x in trades[-5:]][::-1]
    yr = [x for x in trades if x["exitT"] > h4.index[-1] - pd.Timedelta(days=365)]
    out["year"] = {"trades": len(yr), "R": round(sum(x["R"] for x in yr), 1),
                   "wins": sum(1 for x in yr if x["R"] > 0)}
    return out


# ---------- 4-hour bias for the CRT futures ----------
BIAS_SYMS = [("MNQ", "NQ=F", "Nasdaq"), ("ES", "ES=F", "S&P 500"), ("MYM", "YM=F", "Dow"), ("MGC", "GC=F", "Gold")]


def bias4h():
    """Direction to look for on each future, from CME-aligned 4h candles (18:00 ET start).
    Vote 1, structure: last closed 4h candle vs the one before (close beyond = continuation,
    sweep and close back inside = CRT reversal, inside/outside = no vote).
    Vote 2, trend: price vs 4h EMA 20 and EMA 50 stacked."""
    out = []
    origin = pd.Timestamp("2026-01-04 18:00", tz=ET)
    now = pd.Timestamp.now(tz=ET)
    for code, sym, name in BIAS_SYMS:
        try:
            d = bars(sym, "60d", "60m")
            x = d.resample("4h", origin=origin).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            cur = x.iloc[-1] if x.index[-1] + pd.Timedelta(hours=4) > now else None
            x = x[x.index + pd.Timedelta(hours=4) <= now]
            p, c = x.iloc[-2], x.iloc[-1]
            last = float(d.close.iloc[-1])
            if c.close > p.high: v1, w1 = 1, f"Last 4h candle closed above the prior 4h high ({p.high:,.2f}): bullish break"
            elif c.close < p.low: v1, w1 = -1, f"Last 4h candle closed below the prior 4h low ({p.low:,.2f}): bearish break"
            elif c.high > p.high and c.low >= p.low: v1, w1 = -1, f"Last 4h candle swept the prior 4h high ({p.high:,.2f}) and closed back inside: bearish CRT"
            elif c.low < p.low and c.high <= p.high: v1, w1 = 1, f"Last 4h candle swept the prior 4h low ({p.low:,.2f}) and closed back inside: bullish CRT"
            else: v1, w1 = 0, "Last 4h candle stayed inside the prior one (or took both sides): no signal"
            e20 = x.close.ewm(span=20, adjust=False).mean().iloc[-1]
            e50 = x.close.ewm(span=50, adjust=False).mean().iloc[-1]
            if last > e20 > e50: v2, w2 = 1, f"4h trend up: price above EMA 20 ({e20:,.2f}) above EMA 50 ({e50:,.2f})"
            elif last < e20 < e50: v2, w2 = -1, f"4h trend down: price below EMA 20 ({e20:,.2f}) below EMA 50 ({e50:,.2f})"
            else: v2, w2 = 0, f"4h trend unclear: EMA 20 {e20:,.2f}, EMA 50 {e50:,.2f}"
            if v1 and v1 == v2: side, conf = v1, "High"
            elif v1 and not v2: side, conf = v1, "Medium"
            elif v2 and not v1: side, conf = v2, "Medium"
            elif v1 and v2: side, conf = v1, "Low"  # fresh 4h signal against the trend
            else: side, conf = 0, ""
            note = ""
            if conf == "Low":
                note = "The latest 4h candle points against the 4h trend: take only your best setups."
            out.append({"code": code, "name": name, "side": {1: "LONGS", -1: "SHORTS", 0: "NO BIAS"}[side],
                        "dir": side, "conf": conf, "why": [w1, w2], "note": note, "last": round(last, 2),
                        "prevHi": round(p.high, 2), "prevLo": round(p.low, 2), "hi": round(c.high, 2), "lo": round(c.low, 2),
                        "candle": fmt_t(x.index[-1]), "candleEnd": fmt_t(x.index[-1] + pd.Timedelta(hours=4)),
                        "nextUpdate": fmt_t((cur.name if cur is not None else x.index[-1] + pd.Timedelta(hours=4)) + pd.Timedelta(hours=4))})
        except Exception as e:
            out.append({"code": code, "name": name, "side": None, "error": f"{type(e).__name__}"})
    return out


QUOTE_SYMS = ["GC=F", "NQ=F", "ES=F", "YM=F", "^VIX", "DX-Y.NYB", "^TNX", "CL=F", "BTC-USD"]
MOVE_NAMES = {"GC=F": "Gold", "NQ=F": "Nasdaq", "ES=F": "S&P 500", "YM=F": "Dow", "BTC-USD": "Bitcoin"}


def quotes():
    """Latest price and change vs the prior session close, for the non-crypto markets."""
    out = {}
    for sym in QUOTE_SYMS:
        try:
            res = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range=5d&interval=5m")["chart"]["result"][0]
            m = res["meta"]
            last, prev = m.get("regularMarketPrice"), m.get("previousClose")
            if last:
                out[sym] = {"last": round(last, 2), "chg": round((last / prev - 1) * 100, 2) if prev else None,
                            "t": fmt_t(pd.Timestamp(m["regularMarketTime"], unit="s", tz="UTC"))}
                # sharp-move check: last 15 minutes vs this market's typical 15-minute move
                c = pd.Series(res["indicators"]["quote"][0]["close"], index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).dropna()
                if sym in MOVE_NAMES and len(c) > 60 and (pd.Timestamp.now(tz="UTC") - c.index[-1]) < pd.Timedelta(minutes=30):
                    r15 = (c / c.shift(3) - 1).dropna() * 100
                    typ = r15.abs().median()
                    mv = float(r15.iloc[-1])
                    out[sym]["move15"] = round(mv, 2)
                    if typ and abs(mv) >= max(4 * typ, 0.35 if sym != "BTC-USD" else 1.0):
                        out[sym]["shock"] = {"name": MOVE_NAMES[sym], "pct": round(mv, 2), "x": round(abs(mv) / typ, 1)}
        except Exception:
            pass
    return out


def all_bots():
    now_utc = dt.datetime.now(dt.timezone.utc)
    res = {"built": fmt_t(now_utc), "bots": {}, "errors": []}
    res["quotes"] = quotes()
    res["moves"] = [dict(sym=k, **v["shock"]) for k, v in res["quotes"].items() if "shock" in v]
    try:
        import news
        res["breaking"] = news.breaking(log=lambda *a: None)
    except Exception as e:
        res["errors"].append(f"breaking: {type(e).__name__}: {e}")
    try:
        res["bias"] = bias4h()
    except Exception as e:
        res["errors"].append(f"bias: {type(e).__name__}: {e}")
    for k in ("MNQ", "MGC"):
        try:
            res["bots"][k] = orb_bot(k)
        except Exception as e:
            res["errors"].append(f"{k}: {type(e).__name__}: {e}")
    try:
        res["bots"]["BTC"] = btc_bot()
    except Exception as e:
        res["errors"].append(f"BTC: {type(e).__name__}: {e}")
    return res


if __name__ == "__main__":
    import sys
    b = all_bots()
    for k, v in b["bots"].items():
        if k == "BTC":
            print(k, v["phase"], {x: v.get(x) for x in ("entry", "stop", "openR", "trigger", "distPct", "year")})
            continue
        for w in ("previous", "current"):
            s = v[w]
            print(k, w, s["date"], s["phase"], s.get("bias"), s.get("reason", ""), {x: s.get(x) for x in ("entry", "stop", "target", "riskUsd", "resultR", "openR")})
            for e in s["events"]:
                print("    ", e["et"], "|", e["text"])
    print(b["errors"])
