"""
ranking.py
----------
Turn today's snapshot (one row per stock) into a ranked opportunity list.

opportunity_score rewards:
  - large |annualized basis|            (bigger mispricing)
  - large basis Z-score vs own history  (unusual FOR THIS STOCK, not just big)
  - high volume in both legs            (you can actually execute)
and penalizes:
  - wide bid-ask                        (execution cost eats the edge)
"""

import pandas as pd
import numpy as np


def zscore_vs_history(current_basis: float, history: pd.Series) -> float:
    if history is None or len(history) < 10:
        return np.nan
    mu, sigma = history.mean(), history.std(ddof=0)
    if sigma == 0 or np.isnan(sigma):
        return np.nan
    return (current_basis - mu) / sigma


def compute_opportunity_score(row: pd.Series) -> float:
    """
    row must have: basis_annualized_pct, basis_zscore, min_leg_volume, bid_ask_width_pct
    All inputs pre-computed; this just combines them.
    """
    if pd.isna(row.get("basis_annualized_pct")) or pd.isna(row.get("min_leg_volume")):
        return np.nan

    magnitude = abs(row["basis_annualized_pct"])
    unusualness = abs(row.get("basis_zscore", 0)) if pd.notna(row.get("basis_zscore")) else 1.0
    liquidity = np.log1p(row["min_leg_volume"])  # dampen huge volume differences
    friction = 1 + (row.get("bid_ask_width_pct", 0) or 0) * 10  # penalize wide spreads

    score = (magnitude * unusualness * liquidity) / friction
    return score


def rank_opportunities(snapshot: pd.DataFrame, history_lookup: dict = None) -> pd.DataFrame:
    """
    snapshot: today's cross-section, one row per stock, with columns:
        symbol, basis_annualized_pct, futures_volume, options_volume, bid_ask_width_pct
    history_lookup: optional dict {symbol: pd.Series of past basis_annualized_pct}
        used to compute the z-score. If omitted, z-score defaults to 1.0 (neutral).
    """
    df = snapshot.copy()
    df["min_leg_volume"] = df[["futures_volume", "options_volume"]].min(axis=1)

    if history_lookup:
        df["basis_zscore"] = df.apply(
            lambda r: zscore_vs_history(r["basis_annualized_pct"], history_lookup.get(r["symbol"])),
            axis=1,
        )
    else:
        df["basis_zscore"] = 1.0

    df["opportunity_score"] = df.apply(compute_opportunity_score, axis=1)
    df = df.sort_values("opportunity_score", ascending=False, na_position="last").reset_index(drop=True)
    return df
