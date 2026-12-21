"""Panel feature engineering, consecutive-year lag/lead verification, and CRE matrix builder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    CORE_CONFOUNDERS,
    CPI_MAX,
    CPI_MIN,
    END_YEAR,
    HIKE_MAX,
    HIKE_MIN,
    MIN_OBS_PER_COUNTRY,
    RIR_MAX,
    RIR_MIN,
    START_YEAR,
    TREATMENT_COL,
)


@dataclass(frozen=True)
class PreparedPanel:
    """Container holding a clean horizon-specific estimation panel and metadata."""

    data: pd.DataFrame
    horizon: int
    outcome_col: str
    treatment_col: str
    core_confounders: list[str]
    cre_cols: list[str]
    year_fe_cols: list[str]
    all_adjustment_cols: list[str]
    missingness_report: dict[str, float]
    n_obs: int
    n_countries: int
    policy_year_min: int
    policy_year_max: int
    outcome_year_min: int
    outcome_year_max: int


def engineer_panel_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Construct panel lags, leads, real rate hikes, FX depreciation, and log GDP/capita.

    Uses exact calendar-year alignment (`(economy, year +/- h)`) on a complete annual
    index so missing intermediate years never produce spurious multi-year jumps.
    """
    df = (
        raw_df.loc[raw_df["year"].between(START_YEAR, END_YEAR)]
        .copy()
        .sort_values(["economy", "year"])
        .reset_index(drop=True)
    )

    # Exact calendar-year lookups via multi-index reindexing onto contiguous annual grid
    econs = df["economy"].unique()
    min_yr, max_yr = int(df["year"].min()), int(df["year"].max())
    full_idx = pd.MultiIndex.from_product(
        [econs, range(min_yr, max_yr + 1)], names=["economy", "year"]
    )
    grid = df.set_index(["economy", "year"]).reindex(full_idx)
    g_grid = grid.groupby(level="economy", group_keys=False)

    grid["real_rate_lag1"] = g_grid["real_interest_rate"].shift(1)
    grid["cpi_inflation_lag1"] = g_grid["cpi_inflation"].shift(1)
    fx_lag1 = g_grid["exchange_rate"].shift(1)

    # Treatment: annual real interest rate hike (percentage points, r_{i,t} - r_{i,t-1})
    grid[TREATMENT_COL] = grid["real_interest_rate"] - grid["real_rate_lag1"]

    # Annual exchange rate depreciation (%): 100 * ln(FX_t / FX_{t-1}); positive = depreciation
    valid_fx = (grid["exchange_rate"] > 0) & (fx_lag1 > 0)
    grid["fx_depreciation"] = np.where(
        valid_fx,
        (np.log(grid["exchange_rate"]) - np.log(fx_lag1)) * 100.0,
        np.nan,
    )

    # Log real GDP per capita (constant 2015 USD)
    grid["log_gdp_per_capita"] = np.where(
        grid["gdp_per_capita"] > 0,
        np.log(grid["gdp_per_capita"]),
        np.nan,
    )

    # Outcomes at dynamic horizons h = 0, 1, 2 calendar years
    grid["cpi_inflation_lead0"] = grid["cpi_inflation"]
    for h in (1, 2):
        grid[f"cpi_inflation_lead{h}"] = g_grid["cpi_inflation"].shift(-h)

    # Return only the observed rows present in the original panel with exact aligned features
    obs_idx = pd.MultiIndex.from_frame(df[["economy", "year"]])
    return grid.loc[obs_idx].reset_index()


def compute_missingness_audit(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Return percentage missingness for each variable on the core (CPI + RIR) panel."""
    base = df.dropna(subset=["cpi_inflation", "real_interest_rate"])
    return {
        col: round(float(base[col].isna().mean() * 100.0), 2)
        for col in columns
        if col in base.columns
    }


def prepare_estimation_panel(
    engineered_df: pd.DataFrame,
    horizon: int = 1,
    confounders: list[str] | None = None,
    cpi_bounds: tuple[float, float] = (CPI_MIN, CPI_MAX),
    rir_bounds: tuple[float, float] = (RIR_MIN, RIR_MAX),
    hike_bounds: tuple[float, float] = (HIKE_MIN, HIKE_MAX),
    min_obs_per_country: int = MIN_OBS_PER_COUNTRY,
) -> PreparedPanel:
    """Filter hyperinflation regimes, drop incomplete cases, and build Mundlak CRE + Year FE.

    Notes on Panel Fixed Effects in Double Machine Learning:
    One-hot country dummies fail under country-grouped cross-fitting (`GroupKFold`),
    because held-out countries have zero support in the training folds. Following
    Mundlak (1978) and Clarke & Polselli (2025, *Econometrics Journal*), we include
    country-level time averages (`cre_*`) of all time-varying confounders (Correlated
    Random Effects) alongside calendar-year fixed effects (`yr_*`). This absorbs
    time-invariant unobserved country heterogeneity correlated with macroeconomic
    confounders while generalizing cleanly across cross-fitting folds without leakage.
    """
    if horizon not in (0, 1, 2):
        raise ValueError(f"Supported horizons are 0, 1, 2; got {horizon}.")

    outcome_col = f"cpi_inflation_lead{horizon}"
    if horizon == 0:
        # For contemporaneous h=0 comparison, replace contemporaneous CPI with lagged CPI
        base_confs = [
            "cpi_inflation_lag1" if c == "cpi_inflation" else c
            for c in (confounders or CORE_CONFOUNDERS)
        ]
    else:
        base_confs = list(confounders or CORE_CONFOUNDERS)

    missing_audit = compute_missingness_audit(
        engineered_df, [TREATMENT_COL, outcome_col] + base_confs
    )

    cpi_lo, cpi_hi = cpi_bounds
    rir_lo, rir_hi = rir_bounds
    hike_lo, hike_hi = hike_bounds

    # Exclude chronic hyperinflation / systemic monetary collapse regimes
    cpi_control_col = "cpi_inflation_lag1" if horizon == 0 else "cpi_inflation"
    mask = (
        engineered_df[outcome_col].between(cpi_lo, cpi_hi)
        & engineered_df[cpi_control_col].between(cpi_lo, cpi_hi)
        & engineered_df["real_interest_rate"].between(rir_lo, rir_hi)
        & engineered_df["real_rate_lag1"].between(rir_lo, rir_hi)
        & engineered_df[TREATMENT_COL].between(hike_lo, hike_hi)
    )

    meta_cols = ["economy", "country_name", "region", "income_level", "year"]
    required_cols = [TREATMENT_COL, outcome_col] + base_confs
    keep_cols = list(dict.fromkeys(meta_cols + required_cols + ["cpi_inflation"]))

    sub = engineered_df.loc[mask, keep_cols].dropna(subset=required_cols).copy()

    # Retain economies with sufficient within-country observations
    counts = sub["economy"].value_counts()
    valid_econs = counts[counts >= min_obs_per_country].index
    sub = sub.loc[sub["economy"].isin(valid_econs)].sort_values(["economy", "year"]).reset_index(drop=True)

    # Construct Mundlak Correlated Random Effects (country time-means of confounders)
    cre_cols: list[str] = []
    for col in base_confs:
        cre_name = f"cre_{col}"
        sub[cre_name] = sub.groupby("economy")[col].transform("mean")
        cre_cols.append(cre_name)

    # Construct calendar-year fixed-effect indicators (global macro / COVID / inflation shocks)
    year_dummies = pd.get_dummies(sub["year"], prefix="yr", drop_first=True, dtype=float)
    year_fe_cols = list(year_dummies.columns)
    sub = pd.concat([sub, year_dummies], axis=1)

    all_adjustment_cols = base_confs + cre_cols + year_fe_cols

    return PreparedPanel(
        data=sub,
        horizon=horizon,
        outcome_col=outcome_col,
        treatment_col=TREATMENT_COL,
        core_confounders=base_confs,
        cre_cols=cre_cols,
        year_fe_cols=year_fe_cols,
        all_adjustment_cols=all_adjustment_cols,
        missingness_report=missing_audit,
        n_obs=len(sub),
        n_countries=int(sub["economy"].nunique()),
        policy_year_min=int(sub["year"].min()),
        policy_year_max=int(sub["year"].max()),
        outcome_year_min=int(sub["year"].min() + horizon),
        outcome_year_max=int(sub["year"].max() + horizon),
    )
