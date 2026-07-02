"""
synthetic.py
------------
Core arbitrage math:
  - Build synthetic future from option chain via put-call parity
  - Compute basis (synthetic vs actual future), raw and annualized
  - Compute implied borrow/carry rate and implied dividend from the chain
  - Estimate bid-ask width (liquidity noise) so you can filter false positives

Put-call parity (European, dividend-adjusted):
    C - P = S - K*e^(-r*T) - PV(dividends)
=>  Synthetic_Future = K + (C - P) + PV(dividends)     [approx, at strike K]
or equivalently, solving for the *implied forward*:
    F_synthetic = K + (C - P)
This F_synthetic should equal the traded futures price F_actual absent
carry/dividend/borrow distortions. The gap between them IS your signal.
"""

import numpy as np
import pandas as pd
from datetime import datetime


def nearest_atm_strike(chain_df: pd.DataFrame, spot: float) -> float:
    """Pick the strike closest to spot to minimize skew contamination."""
    strikes = chain_df["strikePrice"].unique()
    return min(strikes, key=lambda k: abs(k - spot))


def parse_option_chain(raw_json: dict, expiry: str) -> pd.DataFrame:
    """
    Normalize NSE's option-chain JSON into a flat DataFrame with columns:
    strikePrice, CE_bid, CE_ask, CE_ltp, PE_bid, PE_ask, PE_ltp, expiryDate
    Filter to a single expiry to keep the synthetic calc clean.
    """
    rows = []
    for rec in raw_json.get("records", {}).get("data", []):
        if rec.get("expiryDate") != expiry:
            continue
        strike = rec["strikePrice"]
        ce = rec.get("CE", {})
        pe = rec.get("PE", {})
        rows.append({
            "strikePrice": strike,
            "expiryDate": expiry,
            "CE_bid": ce.get("bidprice"), "CE_ask": ce.get("askPrice"), "CE_ltp": ce.get("lastPrice"),
            "PE_bid": pe.get("bidprice"), "PE_ask": pe.get("askPrice"), "PE_ltp": pe.get("lastPrice"),
            "CE_OI": ce.get("openInterest"), "PE_OI": pe.get("openInterest"),
            "CE_vol": ce.get("totalTradedVolume"), "PE_vol": pe.get("totalTradedVolume"),
        })
    return pd.DataFrame(rows).sort_values("strikePrice").reset_index(drop=True)


def compute_synthetic_future(chain_df: pd.DataFrame, spot: float, use_mid: bool = True) -> dict:
    """
    Build the synthetic future at the ATM strike.
    use_mid=True uses (bid+ask)/2 to avoid last-traded-price staleness;
    falls back to LTP if quotes are missing (illiquid strike).
    """
    k = nearest_atm_strike(chain_df, spot)
    row = chain_df[chain_df["strikePrice"] == k].iloc[0]

    def px(bid, ask, ltp):
        if use_mid and pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0:
            return (bid + ask) / 2
        return ltp

    call_px = px(row["CE_bid"], row["CE_ask"], row["CE_ltp"])
    put_px = px(row["PE_bid"], row["PE_ask"], row["PE_ltp"])

    if call_px is None or put_px is None or pd.isna(call_px) or pd.isna(put_px):
        return {"strike": k, "synthetic_future": np.nan, "call_px": call_px, "put_px": put_px,
                "bid_ask_width_pct": np.nan}

    synthetic_future = k + (call_px - put_px)

    # liquidity noise proxy: average relative bid-ask width across CE/PE at this strike
    widths = []
    for bid, ask in [(row["CE_bid"], row["CE_ask"]), (row["PE_bid"], row["PE_ask"])]:
        if pd.notna(bid) and pd.notna(ask) and bid > 0:
            widths.append((ask - bid) / bid)
    bid_ask_width_pct = float(np.mean(widths)) if widths else np.nan

    return {
        "strike": k,
        "synthetic_future": synthetic_future,
        "call_px": call_px,
        "put_px": put_px,
        "bid_ask_width_pct": bid_ask_width_pct,
    }


def compute_basis(synthetic_future: float, actual_future: float, spot: float,
                   days_to_expiry: int) -> dict:
    """
    Raw basis, annualized basis (comparable across stocks/expiries),
    and implied carry rate from the ACTUAL future (for factor regression).
    """
    if days_to_expiry <= 0 or actual_future is None or np.isnan(actual_future):
        return {"basis": np.nan, "basis_annualized_pct": np.nan, "implied_carry_rate_pct": np.nan}

    basis = synthetic_future - actual_future
    basis_annualized_pct = (basis / actual_future) * (365 / days_to_expiry) * 100

    # implied carry rate embedded in the *actual* futures price: F = S * e^(r*T)
    t = days_to_expiry / 365
    implied_carry_rate_pct = (np.log(actual_future / spot) / t) * 100 if spot > 0 else np.nan

    return {
        "basis": basis,
        "basis_annualized_pct": basis_annualized_pct,
        "implied_carry_rate_pct": implied_carry_rate_pct,
    }


def atm_skew(chain_df: pd.DataFrame, spot: float, width: int = 2) -> float:
    """
    Rough skew proxy: IV-free version using price skew between OTM put and
    OTM call `width` strikes away from ATM, normalized by ATM straddle price.
    A cleaner version would back out IV per strike (Black-Scholes) -- this is
    a fast proxy for the regression's skew term.
    """
    strikes = sorted(chain_df["strikePrice"].unique())
    atm = nearest_atm_strike(chain_df, spot)
    idx = strikes.index(atm)
    if idx - width < 0 or idx + width >= len(strikes):
        return np.nan
    otm_put_strike = strikes[idx - width]   # below spot
    otm_call_strike = strikes[idx + width]  # above spot

    put_row = chain_df[chain_df["strikePrice"] == otm_put_strike].iloc[0]
    call_row = chain_df[chain_df["strikePrice"] == otm_call_strike].iloc[0]
    atm_row = chain_df[chain_df["strikePrice"] == atm].iloc[0]

    atm_straddle = (atm_row["CE_ltp"] or 0) + (atm_row["PE_ltp"] or 0)
    if not atm_straddle:
        return np.nan

    skew = ((put_row["PE_ltp"] or 0) - (call_row["CE_ltp"] or 0)) / atm_straddle
    return skew
