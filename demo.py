"""
demo.py
-------
Run the synthetic-vs-actual futures basis pipeline.

Default mode uses real NSE data through nse_client.py / nselib:
    uv run python demo.py

Offline math demo is still available:
    uv run python demo.py --fake
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from nse_client import NSEClient
from ranking import rank_opportunities
from regression import FACTOR_INTERPRETATION, run_factor_regression
from synthetic import atm_skew, compute_basis, compute_synthetic_future

np.random.seed(42)


DEFAULT_SYMBOLS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]


def fake_option_chain(spot, strikes_range=20, step=10):
    strikes = np.arange(spot - strikes_range * step, spot + strikes_range * step, step)
    rows = []
    for k in strikes:
        intrinsic_call = max(spot - k, 0)
        intrinsic_put = max(k - spot, 0)
        time_value = np.random.uniform(5, 15)
        ce_mid = intrinsic_call + time_value
        pe_mid = intrinsic_put + time_value
        spread_pct = np.random.uniform(0.005, 0.03)
        rows.append({
            "strikePrice": k,
            "CE_bid": ce_mid * (1 - spread_pct), "CE_ask": ce_mid * (1 + spread_pct), "CE_ltp": ce_mid,
            "PE_bid": pe_mid * (1 - spread_pct), "PE_ask": pe_mid * (1 + spread_pct), "PE_ltp": pe_mid,
            "CE_OI": np.random.randint(1000, 50000), "PE_OI": np.random.randint(1000, 50000),
            "CE_vol": np.random.randint(100, 20000), "PE_vol": np.random.randint(100, 20000),
        })
    return pd.DataFrame(rows)


def fake_stock_universe():
    return {
        "RELIANCE": {"spot": 2900, "carry_bias": 0.5, "borrow_stress": 0.0},
        "IDEA": {"spot": 14, "carry_bias": 0.1, "borrow_stress": 2.5},
        "PVRINOX": {"spot": 1450, "carry_bias": 0.2, "borrow_stress": 0.8},
        "TATASTEEL": {"spot": 165, "carry_bias": 0.3, "borrow_stress": 0.1},
        "ZOMATO": {"spot": 230, "carry_bias": 1.2, "borrow_stress": 0.3},
    }


def build_fake_daily_panel(n_days=25):
    universe = fake_stock_universe()
    rows = []
    for day in range(n_days):
        for symbol, params in universe.items():
            spot = params["spot"] * (1 + np.random.normal(0, 0.01))
            days_to_expiry = 30 - (day % 30)

            chain = fake_option_chain(spot)
            synth = compute_synthetic_future(chain, spot)

            t = days_to_expiry / 365
            base_rate = 0.065
            noise = np.random.normal(0, 0.15)
            actual_future = (
                spot * np.exp((base_rate + params["carry_bias"] / 100) * t)
                + params["borrow_stress"] * np.random.uniform(0.5, 1.5)
                + noise
            )

            basis_metrics = compute_basis(synth["synthetic_future"], actual_future, spot, days_to_expiry)
            skew = atm_skew(chain, spot)

            rows.append({
                "symbol": symbol,
                "date": day,
                "spot": spot,
                "actual_future": actual_future,
                "synthetic_future": synth["synthetic_future"],
                "basis": basis_metrics["basis"],
                "basis_annualized_pct": basis_metrics["basis_annualized_pct"],
                "implied_carry_rate_pct": basis_metrics["implied_carry_rate_pct"],
                "days_to_expiry": days_to_expiry,
                "dividend_flag": 1 if (symbol == "TATASTEEL" and day == 10) else 0,
                "bid_ask_width_pct": synth["bid_ask_width_pct"],
                "atm_skew": skew,
                "futures_volume": np.random.randint(5000, 200000),
                "options_volume": np.random.randint(2000, 150000),
            })
    return pd.DataFrame(rows)


def parse_date(value: str | None) -> date:
    if not value:
        return date.today()
    if "-" in value:
        parts = value.split("-")
        if len(parts[0]) == 4:
            parsed = pd.to_datetime(value, format="%Y-%m-%d", errors="raise")
        else:
            parsed = pd.to_datetime(value, dayfirst=True, errors="raise")
    else:
        parsed = pd.to_datetime(value, dayfirst=True, errors="raise")
    return parsed.date()


def normalize_date(value) -> date | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if "-" in text:
        parts = text.split("-")
        if len(parts[0]) == 4:
            parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        else:
            parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    else:
        parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def to_number(value):
    return pd.to_numeric(value, errors="coerce")


def load_bhavcopy(client: NSEClient, requested_date: date, lookback_days: int = 7):
    """Try requested_date, then previous days; bhavcopy is absent on holidays."""
    errors = []
    for days_back in range(lookback_days + 1):
        trade_date = requested_date - timedelta(days=days_back)
        try:
            bhav = client.get_fo_bhavcopy(trade_date)
            if not bhav.empty:
                return trade_date, bhav
            errors.append(f"{trade_date}: empty bhavcopy")
        except Exception as exc:
            errors.append(f"{trade_date}: {exc}")
    raise RuntimeError("Could not load F&O bhavcopy. Tried:\n  " + "\n  ".join(errors))


def select_future_row(
    bhavcopy: pd.DataFrame,
    symbol: str,
    trade_date: date,
    expiry: date | None,
) -> pd.Series:
    rows = bhavcopy[
        (bhavcopy["TckrSymb"].astype(str).str.upper() == symbol.upper())
        & (bhavcopy["FinInstrmTp"].astype(str).str.upper() == "STF")
    ].copy()
    if rows.empty:
        raise ValueError(f"No stock-future rows found in bhavcopy for {symbol}")

    rows["expiry_date"] = rows["XpryDt"].map(normalize_date)
    rows = rows.dropna(subset=["expiry_date"]).copy()
    if expiry:
        rows = rows[rows["expiry_date"] == expiry]
    else:
        rows = rows[rows["expiry_date"] >= trade_date].sort_values("expiry_date")

    if rows.empty:
        wanted = expiry.isoformat() if expiry else "nearest unexpired"
        raise ValueError(f"No {wanted} stock-future row found for {symbol}")
    return rows.iloc[0]


def option_chain_to_synthetic_df(chain: pd.DataFrame, expiry: date) -> pd.DataFrame:
    df = chain.copy()
    df["expiry_date"] = df["Expiry_Date"].map(normalize_date)
    df = df[df["expiry_date"] == expiry].copy()
    if df.empty:
        raise ValueError(f"Option chain has no rows for expiry {expiry}")

    result = pd.DataFrame({
        "strikePrice": to_number(df["Strike_Price"]),
        "expiryDate": df["Expiry_Date"],
        "CE_bid": to_number(df["CALLS_Bid_Price"]),
        "CE_ask": to_number(df["CALLS_Ask_Price"]),
        "CE_ltp": to_number(df["CALLS_LTP"]),
        "PE_bid": to_number(df["PUTS_Bid_Price"]),
        "PE_ask": to_number(df["PUTS_Ask_Price"]),
        "PE_ltp": to_number(df["PUTS_LTP"]),
        "CE_OI": to_number(df["CALLS_OI"]),
        "PE_OI": to_number(df["PUTS_OI"]),
        "CE_vol": to_number(df["CALLS_Volume"]),
        "PE_vol": to_number(df["PUTS_Volume"]),
    })
    return result.dropna(subset=["strikePrice"]).sort_values("strikePrice").reset_index(drop=True)


def build_real_daily_panel(symbols: list[str], requested_date: date, expiry: date | None) -> pd.DataFrame:
    client = NSEClient()
    trade_date, bhavcopy = load_bhavcopy(client, requested_date)
    rows = []
    failures = []

    print(f"Using F&O bhavcopy date: {trade_date}")

    for symbol in symbols:
        try:
            future_row = select_future_row(bhavcopy, symbol, trade_date, expiry)
            actual_future = float(future_row["SttlmPric"])
            spot = float(future_row["UndrlygPric"])
            expiry_date = future_row["expiry_date"]
            days_to_expiry = max((expiry_date - trade_date).days, 0)

            chain_raw = client.get_option_chain_df(symbol, expiry_date=expiry_date)
            chain = option_chain_to_synthetic_df(chain_raw, expiry_date)
            synth = compute_synthetic_future(chain, spot)
            basis_metrics = compute_basis(
                synth["synthetic_future"],
                actual_future,
                spot,
                days_to_expiry,
            )

            rows.append({
                "symbol": symbol.upper(),
                "date": trade_date,
                "expiry": expiry_date,
                "spot": spot,
                "actual_future": actual_future,
                "synthetic_future": synth["synthetic_future"],
                "basis": basis_metrics["basis"],
                "basis_annualized_pct": basis_metrics["basis_annualized_pct"],
                "implied_carry_rate_pct": basis_metrics["implied_carry_rate_pct"],
                "days_to_expiry": days_to_expiry,
                "dividend_flag": 0,
                "bid_ask_width_pct": synth["bid_ask_width_pct"],
                "atm_skew": atm_skew(chain, spot),
                "futures_volume": float(future_row["TtlTradgVol"]),
                "options_volume": float(chain[["CE_vol", "PE_vol"]].sum(axis=1).max()),
                "strike": synth["strike"],
                "call_px": synth["call_px"],
                "put_px": synth["put_px"],
            })
            print(f"  {symbol}: ok ({expiry_date})")
        except Exception as exc:
            failures.append((symbol, str(exc)))
            print(f"  {symbol}: skipped - {exc}")

    if failures:
        print("\nSkipped symbols:")
        for symbol, reason in failures:
            print(f"  {symbol}: {reason}")

    if not rows:
        raise RuntimeError("No real-data rows could be built. Try a different --date or --symbols list.")
    return pd.DataFrame(rows)


build_real_snapshot = build_real_daily_panel


def resolve_symbols(symbols_arg: str, limit: int | None = None) -> list[str]:
    if symbols_arg.strip().upper() == "ALL":
        client = NSEClient()
        symbols = client.get_fno_stock_list()
        print(f"Loaded {len(symbols)} F&O symbols from NSE.")
    else:
        symbols = [symbol.strip().upper() for symbol in symbols_arg.split(",") if symbol.strip()]

    if limit is not None:
        symbols = symbols[:limit]
        print(f"Limiting run to first {len(symbols)} symbols.")

    if not symbols:
        raise ValueError("No symbols provided.")
    return symbols


def print_snapshot(snapshot: pd.DataFrame):
    columns = [
        "symbol", "expiry", "spot", "actual_future", "synthetic_future",
        "basis_annualized_pct", "bid_ask_width_pct", "futures_volume", "options_volume",
    ]
    print("\n" + "=" * 90)
    print("REAL NSE SNAPSHOT")
    print("=" * 90)
    print(snapshot[columns].to_string(index=False))

    ranked = rank_opportunities(snapshot)
    print("\n" + "=" * 90)
    print("TODAY'S OPPORTUNITY RANKING")
    print("=" * 90)
    print(ranked[["symbol", "basis_annualized_pct", "basis_zscore", "opportunity_score"]].to_string(index=False))


def run_fake_demo():
    panel = build_fake_daily_panel()

    print("=" * 70)
    print("SAMPLE FAKE DAILY PANEL (last 5 rows)")
    print("=" * 70)
    print(panel[["symbol", "date", "basis_annualized_pct", "implied_carry_rate_pct",
                 "bid_ask_width_pct"]].tail())

    print("\n" + "=" * 70)
    print("FACTOR REGRESSION -- dominant driver per stock")
    print("=" * 70)
    reg_results = run_factor_regression(panel)
    print(reg_results[["symbol", "n_obs", "r_squared", "dominant_factor", "dominant_factor_pvalue"]])

    print("\nInterpretation:")
    for _, r in reg_results.iterrows():
        factor = r["dominant_factor"]
        if factor in FACTOR_INTERPRETATION:
            print(f"  {r['symbol']}: {FACTOR_INTERPRETATION[factor]}")

    print("\n" + "=" * 70)
    print("TODAY'S OPPORTUNITY RANKING")
    print("=" * 70)
    today = panel[panel["date"] == panel["date"].max()].copy()
    history_lookup = {
        sym: panel[(panel["symbol"] == sym) & (panel["date"] < panel["date"].max())]["basis_annualized_pct"]
        for sym in panel["symbol"].unique()
    }
    ranked = rank_opportunities(today, history_lookup)
    print(ranked[["symbol", "basis_annualized_pct", "basis_zscore", "opportunity_score"]])


def main():
    parser = argparse.ArgumentParser(description="Run synthetic-vs-actual F&O basis demo.")
    parser.add_argument("--fake", action="store_true", help="run the old offline fake-data demo")
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_SYMBOLS),
        help="comma-separated F&O stock symbols to fetch, or ALL for the full F&O stock list",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="optional cap on symbols processed, useful with --symbols ALL",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="bhavcopy date, e.g. 01-07-2026 or 2026-07-01; defaults to today with fallback",
    )
    parser.add_argument(
        "--expiry",
        default=None,
        help="optional expiry date to force, e.g. 30-07-2026; defaults to nearest unexpired future",
    )
    args = parser.parse_args()

    if args.fake:
        run_fake_demo()
        return

    symbols = resolve_symbols(args.symbols, args.limit)
    snapshot = build_real_daily_panel(
        symbols=symbols,
        requested_date=parse_date(args.date),
        expiry=parse_date(args.expiry) if args.expiry else None,
    )
    print_snapshot(snapshot)


if __name__ == "__main__":
    main()
