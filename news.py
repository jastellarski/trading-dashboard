"""News + economic calendar for the dashboard.

Headlines come from public RSS feeds and Yahoo Finance's news search; each is
tagged with the markets it touches and scored for how market-moving it is
(keyword rules, recency, and how many outlets carry the same story).
The calendar is ForexFactory's weekly JSON (high/medium-impact USD events).
No API keys needed. Every source is optional: a failed feed is skipped.
"""
import re, json, html, time, urllib.request, urllib.parse
import datetime as dt
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

UA = {"User-Agent": "Mozilla/5.0 (dashboard news reader)"}
NY, SYD = ZoneInfo("America/New_York"), ZoneInfo("Australia/Sydney")


def gnews(q):
    return "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": q + " when:1d", "hl": "en-US", "gl": "US", "ceid": "US:en"})


FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("CNBC Markets", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
    ("Google News", gnews("Federal Reserve OR CPI OR inflation OR jobs report OR Treasury yields")),
    ("Google News", gnews("stock market Nasdaq S&P 500")),
    ("Google News", gnews("bitcoin OR crypto OR ethereum")),
    ("Google News", gnews("gold price")),
]
YAHOO_QUERIES = ["bitcoin", "crypto", "gold price", "Federal Reserve", "stock market", "Nasdaq"]

# (category, regex, weight, why it matters)
RULES = [
    ("Fed / rates", r"\b(fed|fomc|powell|rate (cut|hike)s?|interest rates?|central bank|dot plot|fed funds|warsh|hassett)\b", 4,
     "Rate expectations move yields, the dollar, gold and the Nasdaq together."),
    ("Inflation", r"\b(cpi|pce|inflation|ppi|price index)\b", 4,
     "Hot inflation pushes yields up: usually bad for Nasdaq and crypto, mixed for gold."),
    ("Jobs", r"\b(payrolls?|nonfarm|jobs report|jobless|unemployment|jolts|adp)\b", 3,
     "Jobs data reprices Fed cuts; expect fast moves in NQ, ES and gold at the release."),
    ("Growth", r"\b(gdp|recession|ism|pmi|retail sales|consumer confidence)\b", 2,
     "Growth surprises shift risk appetite across indices and crypto."),
    ("Yields / dollar", r"\b(treasur(y|ies)|bond yields?|10-year|dollar index|dxy)\b", 2,
     "Rising yields or dollar weigh on gold, tech and crypto."),
    ("Trade / geopolitics", r"\b(tariffs?|trade war|sanctions?|war|missile|strikes?|ceasefire|china|opec)\b", 3,
     "Risk-off shocks: gold bid, indices and crypto sold."),
    ("Crypto regulation", r"\b(sec|cftc|regulat\w*|lawsuit|stablecoin bill|crypto bill|clarity act|approv\w* etf)\b", 3,
     "Regulatory headlines move the whole crypto complex."),
    ("Crypto flows", r"\b(etf (in|out)flows?|inflows?|outflows?|ibit|microstrategy|strategy inc|saylor|treasury compan\w*|whale)\b", 3,
     "Spot ETF and corporate-treasury flows drive BTC trend days."),
    ("Crypto stress", r"\b(hack(ed)?|exploit|liquidat\w*|depeg|insolven\w*|bankrupt\w*|outage|sell-?off|crash\w*|plunge\w*)\b", 3,
     "Forced selling can extend moves; watch for liquidation cascades."),
    ("Big tech / earnings", r"\b(nvidia|apple|microsoft|amazon|alphabet|google|meta|tesla|broadcom|earnings|guidance)\b", 2,
     "Mega-cap news moves the Nasdaq more than the S&P."),
    ("Gold", r"\b(gold|bullion|precious metals?|central bank buying)\b", 2,
     "Direct driver for GC/MGC."),
    ("Record / extreme", r"\b(record|all-time high|ath|lowest since|highest since|biggest (drop|gain))\b", 1, ""),
]
MARKETS = {
    "BTC": r"\b(bitcoin|btc|crypto\w*|ibit|spot etf|saylor|strategy inc)\b",
    "Gold": r"\b(gold|bullion|precious|silver)\b",
    "Indices": r"\b(nasdaq|s&p|stocks?|equit\w*|dow|wall street|nvidia|apple|microsoft|tech shares|earnings)\b",
    "Macro": r"\b(fed|fomc|powell|cpi|pce|inflation|payrolls?|jobs|gdp|yields?|treasur\w*|dollar|tariffs?|recession)\b",
}


JUNK = re.compile(r"price (today|prediction|forecast|analysis)|predictions?:|\bhow to\b|should you (buy|sell)|"
                  r"\bbest\b.*\b(buy|stocks?|coins?)\b|\btop \d+\b|\bvs\.? |\bquiz\b|\bpodcast\b|\bsponsored\b|"
                  r"\bwhat is\b|\bexplained\b|\bguide\b|\bopinion\b", re.I)


def fetch(url, timeout=15):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    return re.sub(r"\s+", " ", s).strip()


def parse_rss(source, raw):
    out = []
    root = ET.fromstring(raw)
    for it in root.iter("item"):
        title = clean(it.findtext("title"))
        link = (it.findtext("link") or "").strip()
        pub = it.findtext("pubDate")
        try:
            t = parsedate_to_datetime(pub).astimezone(dt.timezone.utc) if pub else None
        except Exception:
            t = None
        src = it.find("source")
        pub_name = clean(src.text) if src is not None and src.text else source
        if source == "Google News" and " - " in title:  # "Headline - Publisher"
            title, pub_name = title.rsplit(" - ", 1)[0], title.rsplit(" - ", 1)[1]
        if title and t:
            out.append({"title": title, "link": link, "t": t, "src": pub_name,
                        "summary": clean(it.findtext("description"))[:300]})
    return out


def yahoo_news(q):
    u = "https://query1.finance.yahoo.com/v1/finance/search?" + urllib.parse.urlencode(
        {"q": q, "newsCount": 15, "quotesCount": 0})
    d = json.loads(fetch(u))
    return [{"title": n["title"], "link": n.get("link", ""), "src": n.get("publisher", "Yahoo"),
             "t": dt.datetime.fromtimestamp(n["providerPublishTime"], dt.timezone.utc), "summary": ""}
            for n in d.get("news", []) if n.get("title")]


def words(s):
    return set(w for w in re.findall(r"[a-z0-9$%.]+", s.lower()) if len(w) > 3)


def collect(hours=30, log=print, feeds=None, yahoo=True):
    items, ok = [], []
    for name, url in (feeds or FEEDS):
        try:
            got = parse_rss(name, fetch(url))
            items += got
            ok.append(f"{name}:{len(got)}")
        except Exception as e:
            log(f"  news feed failed: {name} ({type(e).__name__})")
        time.sleep(0.3)
    for q in (YAHOO_QUERIES if yahoo else []):
        try:
            got = yahoo_news(q)
            items += got
            ok.append(f"Yahoo/{q}:{len(got)}")
        except Exception as e:
            log(f"  yahoo news failed: {q} ({type(e).__name__})")
    log("  news sources: " + ", ".join(ok))

    now = dt.datetime.now(dt.timezone.utc)
    items = [i for i in items if now - i["t"] < dt.timedelta(hours=hours) and i["t"] <= now + dt.timedelta(minutes=10)]
    items = [i for i in items if i["link"].startswith(("https://", "http://"))]
    items = [i for i in items if not JUNK.search(i["title"])]
    items.sort(key=lambda i: i["t"], reverse=True)

    # cluster near-duplicate stories across outlets
    clusters = []
    for it in items:
        w = words(it["title"])
        for c in clusters:
            inter = len(w & c["w"])
            if w and inter / max(1, min(len(w), len(c["w"]))) >= 0.6:
                c["n"] += 1
                c["srcs"].add(it["src"])
                break
        else:
            clusters.append({**it, "w": w, "n": 1, "srcs": {it["src"]}})

    out = []
    for c in clusters:
        text = (c["title"] + " " + c["summary"]).lower()
        cats, score, why = [], 0.0, ""
        for cat, rx, wt, reason in RULES:
            if re.search(rx, text):
                cats.append(cat)
                score += wt
                why = why or reason
        mkts = [m for m, rx in MARKETS.items() if re.search(rx, text)]
        if not cats or not mkts:
            continue
        age_h = (now - c["t"]).total_seconds() / 3600
        score = score * (1 + 0.5 * (len(c["srcs"]) - 1)) * (1.0 if age_h < 6 else 0.8 if age_h < 14 else 0.6)
        out.append({"title": c["title"], "link": c["link"], "src": c["src"], "outlets": len(c["srcs"]),
                    "utc": c["t"].strftime("%Y-%m-%dT%H:%M:%SZ"), "ageH": round(age_h, 1),
                    "cats": cats[:3], "markets": mkts, "why": why, "score": round(score, 2)})
    out.sort(key=lambda x: -x["score"])
    return out, items


# Coin names that are ordinary English words only count in a qualified form.
AMBIGUOUS = {"Near": "NEAR Protocol", "Render": "Render Network", "Optimism": "Optimism network",
             "Cosmos": "Cosmos Hub", "Stellar": "Stellar Lumens", "Aave": "Aave", "Pepe": "Pepe"}


def coin_mentions(items, coins):
    """coins: {TICKER: name}. Returns {TICKER: [headlines in the last 24h]}.
    Matches the coin's name (any case) or its ticker in capitals."""
    now = dt.datetime.now(dt.timezone.utc)
    res = {}
    for tk, name in coins.items():
        nm = AMBIGUOUS.get(name, name)
        rx_name = re.compile(rf"\b{re.escape(nm)}\b", re.I)
        rx_tk = re.compile(rf"(?<![A-Za-z$]){re.escape(tk)}(?![A-Za-z])|\${re.escape(tk)}\b")
        hits, seen = [], set()
        for i in items:
            if now - i["t"] > dt.timedelta(hours=24):
                continue
            t = i["title"]
            if name == "Ethereum" and "Classic" in t:
                continue
            if (rx_name.search(t) or rx_tk.search(t)) and t.lower() not in seen:
                seen.add(t.lower())
                hits.append({"title": t, "link": i["link"], "src": i["src"]})
        res[tk] = hits
    return res


def calendar(log=print):
    """High/medium impact USD events from now to +48h, with Sydney times."""
    try:
        ev = json.loads(fetch("https://nfs.faireconomy.media/ff_calendar_thisweek.json"))
    except Exception as e:
        log(f"  calendar failed ({type(e).__name__})")
        return None
    now = dt.datetime.now(dt.timezone.utc)
    out = []
    for e in ev:
        if e.get("country") != "USD" or e.get("impact") not in ("High", "Medium"):
            continue
        try:
            t = dt.datetime.fromisoformat(e["date"]).astimezone(dt.timezone.utc)
        except Exception:
            continue
        if not (now - dt.timedelta(hours=6) <= t <= now + dt.timedelta(hours=48)):
            continue
        ny = t.astimezone(NY)
        mins = ny.hour * 60 + ny.minute
        flag = ""
        if 9 * 60 + 30 <= mins <= 10 * 60 + 30 and ny.weekday() < 5:
            flag = "Inside the MNQ opening range (9:30–10:30 ET)"
        elif 8 * 60 <= mins < 9 * 60 + 30 and ny.weekday() < 5:
            flag = "Pre-open: can set the gap and your ORB bias"
        elif 14 * 60 <= mins <= 14 * 60 + 45:
            flag = "Afternoon release while an ORB trade may be open"
        out.append({"title": e.get("title", ""), "impact": e["impact"], "utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "sydney": t.astimezone(SYD).strftime("%a %-I:%M%p").replace("AM", "am").replace("PM", "pm"),
                    "et": ny.strftime("%a %-I:%M%p ET").replace("AM", "am").replace("PM", "pm"),
                    "forecast": e.get("forecast") or "", "previous": e.get("previous") or "",
                    "past": t < now, "flag": flag})
    out.sort(key=lambda x: x["utc"])
    return out


# ---------- breaking-news alerts (checked on every refresh, ~4 min) ----------
FAST_FEEDS = [f for f in FEEDS if f[0] in ("CoinDesk", "Cointelegraph", "CNBC", "CNBC Markets")] + [
    ("Google News", gnews("Federal Reserve OR CPI OR inflation OR jobs report OR tariffs OR Treasury yields")),
    ("Google News", gnews("stock market OR Nasdaq OR S&P 500 OR Dow futures")),
    ("Google News", gnews("bitcoin OR crypto")),
    ("Google News", gnews("gold price")),
]
URGENT = re.compile(r"\b(breaking|urgent|flash|just in|alert|surprise\w*|unexpected\w*|emergency|shock\w*|"
                    r"plung\w*|plummet\w*|crash\w*|tumbl\w*|sink\w*|slump\w*|soar\w*|surg\w*|spik\w*|jump\w*|"
                    r"halt\w*|hack\w*|exploit\w*|attack\w*|war\b|invad\w*|missile\w*|default\w*|collapse\w*|"
                    r"record|biggest|worst|steepest|resign\w*|fired|cuts? rates|hikes? rates|raises? rates|lowers? rates)\b", re.I)
HEAVY = {"Fed / rates", "Inflation", "Jobs", "Trade / geopolitics", "Crypto stress", "Crypto regulation", "Yields / dollar"}


LOCAL_NOISE = re.compile(r"\b(per gram|per tola|tola|22k|24k|22-carat|24-carat|carat|sovereign gold|jewell?ery|"
                         r"dubai|uae|karachi|pakistan|kerala|chennai|mumbai|hyderabad|rupees?|rs\.?|dh\d|aed|naira|ringgit|"
                         r"philippine|peso)\b", re.I)
BIG_CB = re.compile(r"\b(fed|fomc|powell|federal reserve|warsh|hassett|u\.?s\.?|us|treasury|ecb|lagarde|bank of japan|boj|"
                    r"ueda|bank of england|boe|pboc|people's bank of china|white house|trump)\b", re.I)


def breaking(log=print, max_age_min=90):
    """Headlines from the last 90 minutes that look market-moving right now."""
    ranked, _ = collect(hours=max_age_min / 60, log=log, feeds=FAST_FEEDS, yahoo=False)
    out = []
    for n in ranked:
        if LOCAL_NOISE.search(n["title"]):
            continue
        if set(n["cats"]) & {"Fed / rates", "Inflation", "Jobs", "Yields / dollar"} and not BIG_CB.search(n["title"]) \
                and not set(n["cats"]) & {"Crypto stress", "Crypto regulation", "Trade / geopolitics"}:
            continue  # another country's rates/inflation news: rarely moves US futures, gold or BTC
        heavy = bool(HEAVY & set(n["cats"]))
        urgent_word = bool(URGENT.search(n["title"]))
        if heavy and (urgent_word or n["outlets"] >= 3 or n["score"] >= 10):
            n["level"] = "high" if (urgent_word and (n["outlets"] >= 2 or n["score"] >= 8)) else "medium"
            out.append(n)
    return out[:4]
