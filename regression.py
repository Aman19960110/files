"""
regression.py
-------------
Given a panel of daily observations (one row per stock per day) with the
basis and candidate factors, run a regression per stock to see which
factor actually explains its spread movement.

    basis_annualized_pct ~ days_to_expiry + dividend_flag + implied_carry_rate
                            + bid_ask_width_pct + oi_mwpl_ratio + atm_skew

Run this WEEKLY (or after you've accumulated ~20-30 daily observations per
stock) -- with fewer data points the regression is unstable and you're
just fitting noise.

NOTE on oi_mwpl_ratio: NSE doesn't publish a free continuous MWPL-utilization
number -- only a binary ban/not-ban flag (see nse_client.get_fo_ban_list()).
This column is OPTIONAL: pass it if you've built your own proxy (e.g. OI
trend velocity), otherwise omit it and it'll be dropped from the regression
automatically.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm


REQUIRED_COLS = [
    "symbol", "date", "basis_annualized_pct", "days_to_expiry",
    "dividend_flag", "implied_carry_rate_pct", "bid_ask_width_pct",
    "atm_skew",
]
OPTIONAL_COLS = ["oi_mwpl_ratio"]


def run_factor_regression(panel: pd.DataFrame, min_obs: int = 15) -> pd.DataFrame:
    """
    panel: long-format DataFrame with REQUIRED_COLS (+ optionally OPTIONAL_COLS),
    multiple rows per symbol. Returns one row per symbol with standardized
    coefficients (so they're comparable in magnitude) plus which factor had
    the largest |coefficient| -> that's your "dominant driver" label.
    """
    missing = [c for c in REQUIRED_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing columns: {missing}")

    factor_cols = [
        "days_to_expiry", "dividend_flag", "implied_carry_rate_pct",
        "bid_ask_width_pct", "atm_skew",
    ]
    factor_cols += [c for c in OPTIONAL_COLS if c in panel.columns]

    results = []
    for symbol, g in panel.groupby("symbol"):
        g = g.dropna(subset=["basis_annualized_pct"] + factor_cols)
        if len(g) < min_obs:
            results.append({"symbol": symbol, "n_obs": len(g), "dominant_factor": "insufficient_data"})
            continue

        # standardize factors so coefficients are comparable
        X = g[factor_cols].copy()
        X_std = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
        X_std = X_std.fillna(0)
        X_std = sm.add_constant(X_std)
        y = g["basis_annualized_pct"]

        try:
            model = sm.OLS(y, X_std).fit()
        except Exception as e:
            results.append({"symbol": symbol, "n_obs": len(g), "dominant_factor": f"regression_failed: {e}"})
            continue

        coefs = model.params.drop("const")
        pvals = model.pvalues.drop("const")
        # dominant factor = largest |coef| among the statistically meaningful ones (p < 0.10)
        sig = coefs[pvals < 0.10]
        dominant = sig.abs().idxmax() if len(sig) > 0 else coefs.abs().idxmax()

        row = {
            "symbol": symbol,
            "n_obs": len(g),
            "r_squared": model.rsquared,
            "dominant_factor": dominant,
            "dominant_factor_pvalue": pvals[dominant],
        }
        for f in factor_cols:
            row[f"coef_{f}"] = coefs[f]
            row[f"pval_{f}"] = pvals[f]
        results.append(row)

    return pd.DataFrame(results).sort_values("r_squared", ascending=False, na_position="last")


FACTOR_INTERPRETATION = {
    "days_to_expiry": "Time decay / calendar effect -- basis converges as expiry nears (normal).",
    "dividend_flag": "Dividend/ex-date driven -- check corporate action calendar.",
    "implied_carry_rate_pct": "Cost-of-carry mismatch -- futures pricing a different funding rate than options.",
    "bid_ask_width_pct": "Liquidity noise -- your 'edge' may just be execution cost, be careful.",
    "oi_mwpl_ratio": "Position-limit driven -- basis blowing out from MWPL constraints, not fundamentals.",
    "atm_skew": "Skew contamination -- your synthetic strike isn't perfectly ATM, or vol skew is the real driver.",
}
