"""Automated verification suite for the monetary policy causal econometrics pipeline."""

from __future__ import annotations

import json
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from monetary_causal.config import (
    COMPARISON_CSV_PATH,
    DAG_PLOT_PATH,
    PROCESSED_PANEL_PATH,
    RAW_PANEL_PATH,
    RESULTS_PLOT_PATH,
    SUMMARY_JSON_PATH,
)
from monetary_causal.dag import build_dowhy_dot_graph
from monetary_causal.models import fit_dowhy_dag, fit_econml_dml, fit_naive_ols
from monetary_causal.preprocessing import engineer_panel_features, prepare_estimation_panel


def test_consecutive_year_lag_lead_integrity() -> None:
    """Missing intermediate years must yield NaN lags/leads rather than multi-year jumps."""
    toy = pd.DataFrame(
        {
            "economy": ["AAA", "AAA", "AAA", "AAA"],
            "country_name": ["Country A"] * 4,
            "region": ["ECS"] * 4,
            "income_level": ["HIC"] * 4,
            "year": [2015, 2016, 2018, 2019],  # gap at 2017
            "cpi_inflation": [2.0, 3.0, 5.0, 4.0],
            "real_interest_rate": [1.0, 2.5, 4.0, 5.0],
            "gdp_growth": [2.0, 2.1, 1.9, 2.2],
            "unemployment": [5.0, 4.8, 4.5, 4.4],
            "broad_money_growth": [6.0, 6.2, 5.8, 6.1],
            "exchange_rate": [1.0, 1.05, 1.10, 1.12],
            "gdp_per_capita": [30000.0] * 4,
            "current_account_gdp": [1.0] * 4,
            "private_credit_gdp": [80.0] * 4,
            "trade_openness": [60.0] * 4,
        }
    )
    eng = engineer_panel_features(toy)
    # 2016 has valid 2015 lag -> hike = 2.5 - 1.0 = 1.5
    assert np.isclose(eng.loc[eng["year"] == 2016, "real_rate_hike"].iloc[0], 1.5)
    # 2018 misses 2017 -> lag and hike must be NaN
    assert pd.isna(eng.loc[eng["year"] == 2018, "real_rate_hike"].iloc[0])
    # 2016 misses 2017 -> lead1 must be NaN, while lead2 (2018) is valid (= 5.0)
    assert pd.isna(eng.loc[eng["year"] == 2016, "cpi_inflation_lead1"].iloc[0])
    assert np.isclose(eng.loc[eng["year"] == 2016, "cpi_inflation_lead2"].iloc[0], 5.0)


def test_raw_and_processed_artifacts_exist() -> None:
    """Verify reproducible pipeline generated raw/processed data, plots, and tables."""
    for path in (
        RAW_PANEL_PATH,
        PROCESSED_PANEL_PATH,
        RESULTS_PLOT_PATH,
        DAG_PLOT_PATH,
        SUMMARY_JSON_PATH,
        COMPARISON_CSV_PATH,
    ):
        assert path.exists(), f"Expected artifact missing: {path}"
        assert path.stat().st_size > 0, f"Artifact is empty: {path}"


def test_causal_dag_is_valid_acyclic_graph() -> None:
    """Verify DoWhy DOT graph parses cleanly and contains no cycles."""
    raw = pd.read_csv(RAW_PANEL_PATH)
    eng = engineer_panel_features(raw)
    panel = prepare_estimation_panel(eng, horizon=1)
    dot = build_dowhy_dot_graph(panel)

    assert "real_rate_hike -> cpi_inflation_lead1;" in dot
    edges = []
    for line in dot.splitlines():
        line = line.strip().rstrip(";")
        if "->" in line:
            u, v = [p.strip() for p in line.split("->")]
            edges.append((u, v))
    g = nx.DiGraph(edges)
    assert nx.is_directed_acyclic_graph(g)
    assert panel.treatment_col in g.nodes
    assert panel.outcome_col in g.nodes


def test_estimators_reproduce_cached_summary() -> None:
    """Verify deterministic reproducibility of Naive OLS, DoWhy DAG, and EconML LinearDML."""
    raw = pd.read_csv(RAW_PANEL_PATH)
    eng = engineer_panel_features(raw)
    panel = prepare_estimation_panel(eng, horizon=1)

    naive = fit_naive_ols(panel)
    dowhy = fit_dowhy_dag(panel, run_refutations=False)
    dml = fit_econml_dml(
        panel,
        display_name="EconML LinearDML (GBR + ElasticNet)",
        compute_cate=False,
    )

    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in summary["baseline_h1"]}

    assert np.isclose(naive.estimate, by_name[naive.name]["estimate"], atol=1e-6)
    assert np.isclose(
        dowhy.estimator_result.estimate,
        by_name[dowhy.estimator_result.name]["estimate"],
        atol=1e-6,
    )
    assert np.isclose(
        dml.estimator_result.estimate,
        by_name[dml.estimator_result.name]["estimate"],
        atol=1e-6,
    )
    assert len(dowhy.backdoor_variables) == len(panel.all_adjustment_cols)
    # Confirm non-trivial out-of-fold predictive power in DML nuisance models
    assert dml.oof_r2_y > 0.60
    assert dml.oof_r2_t > 0.30
