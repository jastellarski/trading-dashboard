# Trading dashboard

Daily analytics for Bitcoin, gold (GC/MGC), Nasdaq (MNQ) and S&P (ES), inputs for the MNQ 60-min ORB and BTC 4h trend setups, and a crypto wild-card watchlist.

- `build.py` pulls Yahoo Finance data and writes `index.html` from `template.html`.
- `.github/workflows/pages.yml` rebuilds every hour and publishes to GitHub Pages.
- In the browser, BTC and watchlist coin prices tick live from Binance's public API.

Local build: `pip install -r requirements.txt && python build.py`, then open `index.html`.
