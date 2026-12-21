"""Reproducible end-to-end entry point for the monetary policy causal econometrics study.

Usage
-----
    python run_analysis.py            # Uses cached WDI CSV if present, else queries wbgapi
    python run_analysis.py --refresh  # Forces a fresh live download from World Bank API via wbgapi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly without installing the package in editable mode
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from monetary_causal.config import (
    COMPARISON_CSV_PATH,
    CORE_CONFOUNDERS,
    DAG_PLOT_PATH,
    DATA_PROCESSED_DIR,
    END_YEAR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_PANEL_PATH,
    RANDOM_SEED,
    REFUTATION_SIMULATIONS,
    RESULTS_PLOT_PATH,
    START_YEAR,
    SUMMARY_JSON_PATH,
)
from monetary_causal.dag import render_causal_dag_figure
from monetary_causal.data_loader import fetch_world_bank_panel
from monetary_causal.models import (
    EstimatorResult,
    benchmark_nuisance_learners,
    fit_dowhy_dag,
    fit_econml_dml,
    fit_naive_ols,
)
from monetary_causal.preprocessing import engineer_panel_features, prepare_estimation_panel
from monetary_causal.visualization import create_comparison_plot


def run_sensitivity_suite(engineered_df: pd.DataFrame) -> list[dict]:
    """Run targeted robustness & sensitivity specifications on the engineered panel."""
    sensitivity_rows: list[dict] = []

    # 1. Stricter inflation regime cap (CPI in [-5%, 25%])
    p_strict = prepare_estimation_panel(
        engineered_df, horizon=1, cpi_bounds=(-5.0, 25.0)
    )
    naive_s = fit_naive_ols(p_strict)
    dowhy_s = fit_dowhy_dag(p_strict, run_refutations=False)
    dml_s = fit_econml_dml(p_strict, compute_cate=False)
    sensitivity_rows.append(
        {
            "specification": "Strict Non-Hyperinflation Cap (CPI in [-5%, 25%], h=1)",
            "n_obs": p_strict.n_obs,
            "n_countries": p_strict.n_countries,
            "naive_ols": round(naive_s.estimate, 4),
            "naive_p": round(naive_s.pvalue_clustered, 4),
            "dowhy_dag": round(dowhy_s.estimator_result.estimate, 4),
            "dowhy_p": round(dowhy_s.estimator_result.pvalue_clustered, 4),
            "econml_dml": round(dml_s.estimator_result.estimate, 4),
            "econml_se": round(dml_s.estimator_result.se_clustered, 4),
            "econml_p": round(dml_s.estimator_result.pvalue_clustered, 4),
        }
    )

    # 2. Expanded confounder set adding Trade Openness (NE.TRD.GNFS.ZS)
    p_trade = prepare_estimation_panel(
        engineered_df,
        horizon=1,
        confounders=CORE_CONFOUNDERS + ["trade_openness"],
    )
    naive_t = fit_naive_ols(p_trade)
    dowhy_t = fit_dowhy_dag(p_trade, run_refutations=False)
    dml_t = fit_econml_dml(p_trade, compute_cate=False)
    sensitivity_rows.append(
        {
            "specification": "Augmented Confounders (+ Trade Openness % GDP, h=1)",
            "n_obs": p_trade.n_obs,
            "n_countries": p_trade.n_countries,
            "naive_ols": round(naive_t.estimate, 4),
            "naive_p": round(naive_t.pvalue_clustered, 4),
            "dowhy_dag": round(dowhy_t.estimator_result.estimate, 4),
            "dowhy_p": round(dowhy_t.estimator_result.pvalue_clustered, 4),
            "econml_dml": round(dml_t.estimator_result.estimate, 4),
            "econml_se": round(dml_t.estimator_result.se_clustered, 4),
            "econml_p": round(dml_t.estimator_result.pvalue_clustered, 4),
        }
    )

    # 3. Sustained Real Interest Rate Level Stance (r_{i,t} -> pi_{i,t+2})
    # Contrasts transitory 1-year hikes against persistent real rate levels at 2-year horizon
    lvl_df = engineered_df.copy()
    lvl_df["real_rate_hike"] = lvl_df["real_interest_rate"]  # reuse column contract cleanly
    lvl_confs = [c for c in CORE_CONFOUNDERS if c != "real_rate_lag1"]
    p_level = prepare_estimation_panel(
        lvl_df,
        horizon=2,
        confounders=lvl_confs,
        hike_bounds=(-30.0, 40.0),
    )
    naive_l = fit_naive_ols(p_level)
    dowhy_l = fit_dowhy_dag(p_level, run_refutations=False)
    dml_l = fit_econml_dml(p_level, compute_cate=False)
    sensitivity_rows.append(
        {
            "specification": "Sustained Real Rate Level Stance (r_{i,t} -> pi_{i,t+2}, h=2)",
            "n_obs": p_level.n_obs,
            "n_countries": p_level.n_countries,
            "naive_ols": round(naive_l.estimate, 4),
            "naive_p": round(naive_l.pvalue_clustered, 4),
            "dowhy_dag": round(dowhy_l.estimator_result.estimate, 4),
            "dowhy_p": round(dowhy_l.estimator_result.pvalue_clustered, 4),
            "econml_dml": round(dml_l.estimator_result.estimate, 4),
            "econml_se": round(dml_l.estimator_result.se_clustered, 4),
            "econml_p": round(dml_l.estimator_result.pvalue_clustered, 4),
        }
    )

    return sensitivity_rows


def main(refresh: bool = False) -> dict:
    """Execute the full econometric research pipeline and persist all artifacts."""
    np.random.seed(RANDOM_SEED)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("MONETARY POLICY CAUSAL ECONOMETRICS: REAL RATE HIKES & CPI INFLATION (2010-2024)")
    print("=" * 78)

    # 1. Data Acquisition via wbgapi (or cached CSV for offline reproducibility)
    raw_df = fetch_world_bank_panel(
        start_year=START_YEAR, end_year=END_YEAR, refresh=refresh, verbose=True
    )
    engineered_df = engineer_panel_features(raw_df)

    # 2. Prepare Baseline Panel (h = 1 year monetary transmission horizon)
    panel_h1 = prepare_estimation_panel(engineered_df, horizon=1)
    panel_h1.data.to_csv(PROCESSED_PANEL_PATH, index=False)
    print(
        f"\n[preprocessing] Baseline Estimation Panel (h=1): "
        f"N = {panel_h1.n_obs:,} obs, {panel_h1.n_countries} sovereign economies, "
        f"policy years {panel_h1.policy_year_min}-{panel_h1.policy_year_max} -> "
        f"CPI outcomes {panel_h1.outcome_year_min}-{panel_h1.outcome_year_max}."
    )

    # Descriptive statistics of baseline panel
    desc_cols = [
        "cpi_inflation_lead1",
        "real_rate_hike",
        "cpi_inflation",
        "real_rate_lag1",
        "gdp_growth",
        "unemployment",
        "broad_money_growth",
        "fx_depreciation",
        "log_gdp_per_capita",
        "current_account_gdp",
        "private_credit_gdp",
    ]
    desc_stats = (
        panel_h1.data[desc_cols]
        .agg(["mean", "std", "min", "median", "max"])
        .T.round(3)
        .to_dict(orient="index")
    )

    # 3. Render Publication Conceptual Causal DAG
    render_causal_dag_figure(DAG_PLOT_PATH)
    print(f"[dag] Saved conceptual Structural Causal DAG diagram to {DAG_PLOT_PATH}")

    # 4. Benchmark First-Stage DML Nuisance Learners under GroupKFold CV
    print("\n[dml] Benchmarking first-stage ML nuisance learners (GroupKFold by country)...")
    nuisance_benchmarks = benchmark_nuisance_learners(panel_h1)
    for b in nuisance_benchmarks:
        print(
            f"  - {b.learner:21s}: OOF R2(Y) = {b.oof_r2_y:+.4f} (RMSE={b.oof_rmse_y:.3f}) | "
            f"OOF R2(T) = {b.oof_r2_t:+.4f} (RMSE={b.oof_rmse_t:.3f})"
        )

    # 5. Estimate Baseline Models (h = 1)
    print("\n[models] Estimating baseline horizon h=1 models (Naive OLS, DoWhy DAG, EconML LinearDML)...")
    naive_h1 = fit_naive_ols(panel_h1)
    dowhy_h1 = fit_dowhy_dag(
        panel_h1, run_refutations=True, n_simulations=REFUTATION_SIMULATIONS
    )
    dml_main_h1 = fit_econml_dml(
        panel_h1,
        model_y_key="GradientBoosting",
        model_t_key="ElasticNetCV",
        display_name="EconML LinearDML (GBR + ElasticNet)",
        compute_cate=True,
    )
    dml_tree_h1 = fit_econml_dml(
        panel_h1,
        model_y_key="GradientBoosting",
        model_t_key="GradientBoosting",
        display_name="EconML LinearDML (GBR + GBR)",
        compute_cate=False,
    )

    baseline_results: list[EstimatorResult] = [
        naive_h1,
        dowhy_h1.estimator_result,
        dml_main_h1.estimator_result,
        dml_tree_h1.estimator_result,
    ]

    print("\n--- Baseline Empirical Estimates (h = 1 Year: Delta r_{i,t} -> CPI_{i,t+1}) ---")
    for r in baseline_results:
        print(
            f"  {r.name:38s}: {r.estimate:+.4f}  "
            f"(Clustered SE={r.se_clustered:.4f}, 95% CI=[{r.ci_lower_clustered:+.4f}, {r.ci_upper_clustered:+.4f}], "
            f"p={r.pvalue_clustered:.4g})"
        )

    print("\n--- DoWhy Causal Refutation Diagnostics (50 Simulations) ---")
    for ref in dowhy_h1.refutations:
        p_str = f"{ref.p_value:.4f}" if ref.p_value is not None else "n/a"
        print(
            f"  {ref.label:30s}: orig={ref.estimated_effect:+.4f} -> "
            f"new={ref.new_effect:+.4f} (p={p_str}) [{'PASS' if ref.passed else 'CHECK'}]"
        )

    # 6. Dynamic Horizon Local Projections (h = 0, 1, 2)
    print("\n[horizons] Running dynamic transmission horizons h = 0, 1, 2...")
    horizon_results: dict[int, dict[str, EstimatorResult]] = {
        1: {
            "naive": naive_h1,
            "dowhy": dowhy_h1.estimator_result,
            "dml": dml_main_h1.estimator_result,
        }
    }
    horizon_meta: dict[int, dict[str, int]] = {
        1: {"n_obs": panel_h1.n_obs, "n_countries": panel_h1.n_countries}
    }

    for h in (0, 2):
        p_h = prepare_estimation_panel(engineered_df, horizon=h)
        naive_h = fit_naive_ols(p_h)
        dowhy_h = fit_dowhy_dag(p_h, run_refutations=False)
        dml_h = fit_econml_dml(
            p_h,
            model_y_key="GradientBoosting",
            model_t_key="ElasticNetCV",
            display_name="EconML LinearDML (GBR + ElasticNet)",
            compute_cate=False,
        )
        horizon_results[h] = {
            "naive": naive_h,
            "dowhy": dowhy_h.estimator_result,
            "dml": dml_h.estimator_result,
        }
        horizon_meta[h] = {"n_obs": p_h.n_obs, "n_countries": p_h.n_countries}
        print(
            f"  h={h} (N={p_h.n_obs:,}, {p_h.n_countries} countries): "
            f"Naive={naive_h.estimate:+.4f} (p={naive_h.pvalue_clustered:.4g}) | "
            f"DoWhy={dowhy_h.estimator_result.estimate:+.4f} (p={dowhy_h.estimator_result.pvalue_clustered:.4g}) | "
            f"DML={dml_h.estimator_result.estimate:+.4f} (p={dml_h.estimator_result.pvalue_clustered:.4g})"
        )

    # 7. Sensitivity Suite
    print("\n[sensitivity] Running robustness specifications...")
    sensitivity_rows = run_sensitivity_suite(engineered_df)
    for row in sensitivity_rows:
        print(
            f"  - {row['specification']}: N={row['n_obs']}, "
            f"Naive={row['naive_ols']:+.4f} (p={row['naive_p']:.4f}), "
            f"DoWhy={row['dowhy_dag']:+.4f} (p={row['dowhy_p']:.4f}), "
            f"DML={row['econml_dml']:+.4f} (p={row['econml_p']:.4f})"
        )

    # 8. Save Publication Comparison Figure (results.png)
    assert dml_main_h1.cate is not None
    create_comparison_plot(
        baseline_results=baseline_results,
        horizon_results=horizon_results,
        cate_result=dml_main_h1.cate,
        refutations=dowhy_h1.refutations,
        nuisance_benchmarks=nuisance_benchmarks,
        sample_cpi_values=panel_h1.data["cpi_inflation"].to_numpy(dtype=float),
        n_obs=panel_h1.n_obs,
        n_countries=panel_h1.n_countries,
        output_path=RESULTS_PLOT_PATH,
    )
    print(f"\n[visualization] Saved publication comparison figure to {RESULTS_PLOT_PATH}")

    # 9. Export Machine-Readable Tables & JSON Summary
    table_rows = []
    for h in (0, 1, 2):
        for key in ("naive", "dowhy", "dml"):
            r = horizon_results[h][key]
            table_rows.append(r.to_dict())
    table_rows.append(dml_tree_h1.estimator_result.to_dict())
    pd.DataFrame(table_rows).to_csv(COMPARISON_CSV_PATH, index=False)

    summary_payload = {
        "metadata": {
            "start_year": START_YEAR,
            "end_year": END_YEAR,
            "random_seed": RANDOM_SEED,
            "raw_rows": int(len(raw_df)),
            "raw_countries": int(raw_df["economy"].nunique()),
            "baseline_n_obs": panel_h1.n_obs,
            "baseline_n_countries": panel_h1.n_countries,
            "baseline_policy_years": [panel_h1.policy_year_min, panel_h1.policy_year_max],
            "baseline_outcome_years": [panel_h1.outcome_year_min, panel_h1.outcome_year_max],
            "missingness_pct_on_core_pair": panel_h1.missingness_report,
            "backdoor_variable_count": len(dowhy_h1.backdoor_variables),
            "horizon_samples": horizon_meta,
        },
        "descriptive_stats": desc_stats,
        "nuisance_benchmarks": [b.to_dict() for b in nuisance_benchmarks],
        "baseline_h1": [r.to_dict() for r in baseline_results],
        "horizons": {
            str(h): {k: v.to_dict() for k, v in res_map.items()}
            for h, res_map in horizon_results.items()
        },
        "cate_h1": dml_main_h1.cate.to_dict(),
        "dowhy_refutations_h1": [ref.to_dict() for ref in dowhy_h1.refutations],
        "sensitivity": sensitivity_rows,
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[outputs] Saved {COMPARISON_CSV_PATH} and {SUMMARY_JSON_PATH}")
    print("\nPipeline completed with ZERO errors.")
    return summary_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Causal impact of real interest rate hikes on CPI inflation (2010-2024 World Bank panel)."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-query live World Bank API via wbgapi instead of reading the cached raw CSV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(refresh=args.refresh)
