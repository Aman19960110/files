# F&O Synthetic-vs-Actual Basis Pipeline

## Files
- `nse_client.py` — pulls option chains, F&O bhavcopy, MWPL data from NSE
- `synthetic.py` — put-call parity math: builds synthetic future, computes basis, carry rate, skew proxy
- `regression.py` — per-stock regression to find which factor dominates the spread
- `ranking.py` — turns a daily snapshot into a ranked opportunity list
- `demo.py` — runs the whole thing on **fake data** so you can see it work with zero setup

## Run the demo first
```bash
cd fo_arbitrage
python3 demo.py
```
This proves the math and the pipeline shape are correct before you touch live data.

## Wiring to real data
1. `client = NSEClient()`
2. For each F&O stock: `client.get_option_chain(symbol)` → `synthetic.parse_option_chain(raw, expiry)`
3. `synthetic.compute_synthetic_future(chain_df, spot)`
4. Get the actual future price from `client.get_fo_bhavcopy(date)` filtered to `INSTRUMENT == 'STF'` (stock futures) for that symbol/expiry
5. `synthetic.compute_basis(...)` → gives you `basis_annualized_pct`
6. Append one row per stock per day to a CSV/DB — this becomes your `panel` for `regression.py`
7. Once you have ~15-20 days of history: `regression.run_factor_regression(panel)`
8. Each morning: build `today` snapshot + `history_lookup` (past basis per symbol) → `ranking.rank_opportunities(...)`

## What's been verified vs. what you still need to check
I don't have live network access to nseindia.com from this sandbox (its egress allowlist is locked to PyPI/GitHub/npm etc.), so I researched NSE's current API/file structure via web search instead of hitting it directly. Verified as current:
- `api/option-chain-equities` JSON shape (`records.data` with nested `CE`/`PE` objects) — still current.
- **Bhavcopy URL changed** — the old `fo{date}bhav.csv.zip` path was discontinued 08-Jul-2024 (NSE Circular 62424). `nse_client.py` now uses the correct replacement: `nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip`, with UDiFF column names (`TckrSymb`, `FinInstrmTp`, `SttlmPric`, `UndrlygPric`, etc.) instead of the old `SYMBOL`/`CLOSE`/`SETTLE_PR` style.
- **MWPL has no free continuous feed** — I'd originally guessed a JSON endpoint (`api/mwpl-symbol`) that doesn't actually exist publicly. The real, confirmed-working source is a binary ban list: `nsearchives.nseindia.com/content/fo/fo_secban.csv` (now `get_fo_ban_list()`). This only tells you *is* a stock banned (OI ≥95% of MWPL), not the smooth 0–100% utilization the original design assumed. `oi_mwpl_ratio` is now an optional regression factor — build your own proxy (e.g. OI trend velocity) or buy NSE's paid data product if you want the continuous number.

Since I still can't execute against the live site, run `nse_client.py`'s `if __name__ == "__main__"` block first thing on your machine — if `get_fno_stock_list()` fails, it's almost always cookies/session (the `_warm_up()` sequence may need an extra retry or a longer sleep) rather than the endpoint itself.

## Known caveats to build guardrails for
- **Low-priced stocks distort carry-rate math** — the demo run shows this (IDEA's annualized carry rate hit four digits from ₹14 stock noise). Filter stocks below some price floor, or clip `implied_carry_rate_pct` to a sane band (e.g. -20% to +20%) before feeding the regression/ranking.
- **Options are physically settled in India** — near expiry, exercise/assignment mechanics create a real (not noise) basis component. Don't be surprised if `days_to_expiry` shows up as a "significant" factor in the regression — that's expected and semi-predictable, not something to arb away.
- **Skew proxy is a shortcut** — `atm_skew()` uses raw option prices, not IV. For production you'll want a proper Black-Scholes IV solver per strike (e.g. via `scipy.optimize.brentq`) if skew turns out to matter for a given stock.
- **Regression needs real history** — don't trust `run_factor_regression` output with under ~15 daily observations per stock; the demo uses 25 just to be safe.
- **XpryDt format may vary** — `get_stock_future_price()` matches on an exact string; check one sample row's date format before wiring up the filter (NSE has used both `25-Jul-2026` and ISO-style dates across different releases).

## Next steps worth doing
- Add dividend calendar ingestion (NSE corporate actions API) to populate `dividend_flag` for real rather than a placeholder.
- Add SLB (securities lending) rate ingestion if you want to explicitly separate "borrow-driven" basis from "carry-driven" basis rather than lumping them into one carry-rate term.
- Persist the daily panel to SQLite/Postgres instead of recomputing — you'll want the history for the z-score and regression to keep growing.
