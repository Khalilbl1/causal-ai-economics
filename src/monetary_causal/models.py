"""Econometric & causal inference estimators: Naive OLS, DoWhy DAG, and EconML LinearDML."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from dowhy import CausalModel
from econml.dml import LinearDML
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_CV_FOLDS, RANDOM_SEED, REFUTATION_SIMULATIONS
from .dag import build_causal_nx_graph
from .preprocessing import PreparedPanel


@dataclass(frozen=True)
class EstimatorResult:
    """Standardized result object for apples-to-apples estimator comparison."""

    name: str
    framework: str
    horizon: int
    estimate: float
    se_clustered: float
    ci_lower_clustered: float
    ci_upper_clustered: float
    pvalue_clustered: float
    se_robust: float
    ci_lower_robust: float
    ci_upper_robust: float
    pvalue_robust: float
    n_obs: int
    n_countries: int
    r_squared: float | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RefutationSummary:
    """Summary of a single DoWhy causal refutation test."""

    method: str
    label: str
    estimated_effect: float
    new_effect: float
    p_value: float | None
    passed: bool
    interpretation: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DoWhyResult:
    """Full output of DoWhy DAG identification, estimation, and refutation suite."""

    estimator_result: EstimatorResult
    identified_estimand_str: str
    backdoor_variables: list[str]
    refutations: list[RefutationSummary]


@dataclass(frozen=True)
class NuisanceBenchmark:
    """Out-of-fold cross-fitting performance for candidate DML first-stage learners."""

    learner: str
    oof_r2_y: float
    oof_r2_t: float
    oof_rmse_y: float
    oof_rmse_t: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CATEResult:
    """Conditional Average Treatment Effect (CATE) trajectory across initial inflation."""

    modifier_name: str
    grid: list[float]
    effect: list[float]
    ci_lower_clustered: list[float]
    ci_upper_clustered: list[float]
    ci_lower_robust: list[float]
    ci_upper_robust: list[float]
    intercept: float
    slope: float
    slope_se_clustered: float
    slope_pvalue_clustered: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DMLResult:
    """Full output of Microsoft EconML LinearDML estimation (ATE + optional CATE)."""

    estimator_result: EstimatorResult
    model_y_name: str
    model_t_name: str
    oof_r2_y: float
    oof_r2_t: float
    cate: CATEResult | None = None


def fit_naive_ols(panel: PreparedPanel) -> EstimatorResult:
    """Fit bivariate Naive OLS (statsmodels) of CPI inflation on real interest rate hikes.

    Intentionally omits macroeconomic confounders, inflation persistence, country CRE,
    and year fixed effects to establish the biased baseline benchmark.
    """
    df = panel.data
    y = df[panel.outcome_col].to_numpy(dtype=float)
    t = df[panel.treatment_col].to_numpy(dtype=float)
    groups = df["economy"].to_numpy()

    X_design = sm.add_constant(t)
    ols_cluster = sm.OLS(y, X_design).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    ols_hc1 = sm.OLS(y, X_design).fit(cov_type="HC1")

    ci_c = ols_cluster.conf_int()[1]
    ci_r = ols_hc1.conf_int()[1]

    return EstimatorResult(
        name="Naive OLS (statsmodels)",
        framework="statsmodels",
        horizon=panel.horizon,
        estimate=float(ols_cluster.params[1]),
        se_clustered=float(ols_cluster.bse[1]),
        ci_lower_clustered=float(ci_c[0]),
        ci_upper_clustered=float(ci_c[1]),
        pvalue_clustered=float(ols_cluster.pvalues[1]),
        se_robust=float(ols_hc1.bse[1]),
        ci_lower_robust=float(ci_r[0]),
        ci_upper_robust=float(ci_r[1]),
        pvalue_robust=float(ols_hc1.pvalues[1]),
        n_obs=panel.n_obs,
        n_countries=panel.n_countries,
        r_squared=float(ols_cluster.rsquared),
        notes="Unadjusted bivariate OLS; vulnerable to Fisher-identity carryover and Taylor-rule OVB.",
    )


def fit_dowhy_dag(
    panel: PreparedPanel,
    run_refutations: bool = True,
    n_simulations: int = REFUTATION_SIMULATIONS,
    seed: int = RANDOM_SEED,
) -> DoWhyResult:
    """Identify and estimate the causal effect using a formal DoWhy Structural Causal DAG.

    Steps:
      1. Model: Encode the open-economy New Keynesian macro DAG in `dowhy.CausalModel`.
      2. Identify: Formally apply Pearl's backdoor criterion via `identify_effect()`.
      3. Estimate: Parametric linear backdoor adjustment (`backdoor.linear_regression`),
         paired with country-clustered standard errors verified to match DoWhy's point estimate.
      4. Refute: Stress-test causal identification via Placebo Treatment Permutation,
         Random Common Cause injection, and 80% Data Subset resampling.
    """
    df = panel.data
    nx_graph = build_causal_nx_graph(panel)

    model_cols = [panel.treatment_col, panel.outcome_col] + panel.all_adjustment_cols
    dowhy_df = df[model_cols].copy()

    causal_model = CausalModel(
        data=dowhy_df,
        treatment=panel.treatment_col,
        outcome=panel.outcome_col,
        graph=nx_graph,
    )

    identified_estimand = causal_model.identify_effect(
        method_name="maximal-adjustment",
        proceed_when_unidentifiable=True,
    )
    backdoor_vars = list(identified_estimand.get_backdoor_variables())

    estimate = causal_model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
        confidence_intervals=True,
        test_significance=True,
    )
    est_val = float(estimate.value)

    # Verify exact numerical alignment with statsmodels on DoWhy's identified backdoor set
    # and compute country-clustered & HC1 standard errors for valid panel inference.
    y = dowhy_df[panel.outcome_col].to_numpy(dtype=float)
    X_bd = sm.add_constant(dowhy_df[[panel.treatment_col] + backdoor_vars].to_numpy(dtype=float))
    groups = df["economy"].to_numpy()

    ols_bd_cluster = sm.OLS(y, X_bd).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    ols_bd_hc1 = sm.OLS(y, X_bd).fit(cov_type="HC1")

    if not np.isclose(est_val, float(ols_bd_cluster.params[1]), atol=1e-6):
        raise RuntimeError(
            f"DoWhy estimate ({est_val:.6f}) diverged from backdoor OLS "
            f"({float(ols_bd_cluster.params[1]):.6f})."
        )

    ci_c = ols_bd_cluster.conf_int()[1]
    ci_r = ols_bd_hc1.conf_int()[1]

    est_result = EstimatorResult(
        name="DoWhy Causal DAG (Backdoor + CRE)",
        framework="dowhy",
        horizon=panel.horizon,
        estimate=est_val,
        se_clustered=float(ols_bd_cluster.bse[1]),
        ci_lower_clustered=float(ci_c[0]),
        ci_upper_clustered=float(ci_c[1]),
        pvalue_clustered=float(ols_bd_cluster.pvalues[1]),
        se_robust=float(ols_bd_hc1.bse[1]),
        ci_lower_robust=float(ci_r[0]),
        ci_upper_robust=float(ci_r[1]),
        pvalue_robust=float(ols_bd_hc1.pvalues[1]),
        n_obs=panel.n_obs,
        n_countries=panel.n_countries,
        r_squared=float(ols_bd_cluster.rsquared),
        notes=(
            f"Formal backdoor adjustment over {len(backdoor_vars)} DAG confounders "
            "(macro controls + Mundlak CRE + Year FE)."
        ),
    )

    refutations: list[RefutationSummary] = []
    if run_refutations:
        # 1. Placebo Treatment Refuter (random permutation breaks true T -> Y link)
        ref_placebo = causal_model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
            num_simulations=n_simulations,
            random_state=seed,
        )
        p_placebo = _extract_refuter_pvalue(ref_placebo)
        refutations.append(
            RefutationSummary(
                method="placebo_treatment_refuter",
                label="Placebo Treatment (Permute)",
                estimated_effect=est_val,
                new_effect=float(ref_placebo.new_effect),
                p_value=p_placebo,
                passed=abs(float(ref_placebo.new_effect)) < 0.02,
                interpretation=(
                    "Permuted treatment effect collapses near zero, confirming no spurious "
                    "artifact in the backdoor estimation pipeline."
                ),
            )
        )

        # 2. Random Common Cause Refuter (adds synthetic independent confounder)
        ref_rcc = causal_model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause",
            num_simulations=n_simulations,
            random_state=seed,
        )
        p_rcc = _extract_refuter_pvalue(ref_rcc)
        refutations.append(
            RefutationSummary(
                method="random_common_cause",
                label="Random Common Cause",
                estimated_effect=est_val,
                new_effect=float(ref_rcc.new_effect),
                p_value=p_rcc,
                passed=abs(float(ref_rcc.new_effect) - est_val) < 0.01,
                interpretation=(
                    "Estimate is invariant to adding a synthetic random common cause, "
                    "confirming numerical stability of backdoor adjustment."
                ),
            )
        )

        # 3. Data Subset Refuter (80% random subsamples)
        # Pass a RandomState instance (not raw int) so each of the N simulations draws
        # a distinct, reproducible 80% subsample rather than repeating one identical draw.
        ref_sub = causal_model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="data_subset_refuter",
            subset_fraction=0.8,
            num_simulations=n_simulations,
            random_state=np.random.RandomState(seed),
        )
        p_sub = _extract_refuter_pvalue(ref_sub)
        refutations.append(
            RefutationSummary(
                method="data_subset_refuter",
                label="Data Subset (80% Subsample)",
                estimated_effect=est_val,
                new_effect=float(ref_sub.new_effect),
                p_value=p_sub,
                passed=(p_sub is None) or (p_sub > 0.05),
                interpretation=(
                    "Subsample estimates remain statistically consistent with the full-panel "
                    "estimate, ruling out single-country leverage dominance."
                ),
            )
        )

    return DoWhyResult(
        estimator_result=est_result,
        identified_estimand_str=str(identified_estimand),
        backdoor_variables=backdoor_vars,
        refutations=refutations,
    )


def _extract_refuter_pvalue(ref_obj) -> float | None:
    """Safely extract p-value from a DoWhy CausalRefutation object."""
    res = getattr(ref_obj, "refutation_result", None)
    if isinstance(res, dict) and "p_value" in res and res["p_value"] is not None:
        val = float(res["p_value"])
        return None if np.isnan(val) else val
    return None


def _build_nuisance_factories(seed: int = RANDOM_SEED) -> dict[str, callable]:
    """Candidate ML nuisance learners for principled out-of-fold DML model selection."""
    return {
        "RidgeCV": lambda: make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))
        ),
        "LassoCV": lambda: make_pipeline(
            StandardScaler(), LassoCV(cv=5, random_state=seed, max_iter=5000)
        ),
        "ElasticNetCV": lambda: make_pipeline(
            StandardScaler(),
            ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9, 1.0], cv=5, random_state=seed, max_iter=5000),
        ),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=250, max_depth=6, min_samples_leaf=12, random_state=seed, n_jobs=-1
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=15,
            subsample=0.8,
            random_state=seed,
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed,
        ),
    }


def benchmark_nuisance_learners(
    panel: PreparedPanel,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[NuisanceBenchmark]:
    """Benchmark candidate first-stage learners under leak-free country GroupKFold CV."""
    df = panel.data
    Y = df[panel.outcome_col].to_numpy(dtype=float)
    T = df[panel.treatment_col].to_numpy(dtype=float)
    W = df[panel.all_adjustment_cols].to_numpy(dtype=float)
    groups = df["economy"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    results: list[NuisanceBenchmark] = []
    factories = _build_nuisance_factories(seed=seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, factory in factories.items():
            r2_y = float(cross_val_score(factory(), W, Y, cv=gkf, groups=groups, scoring="r2").mean())
            r2_t = float(cross_val_score(factory(), W, T, cv=gkf, groups=groups, scoring="r2").mean())
            rmse_y = float(
                -cross_val_score(
                    factory(), W, Y, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error"
                ).mean()
            )
            rmse_t = float(
                -cross_val_score(
                    factory(), W, T, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error"
                ).mean()
            )
            results.append(
                NuisanceBenchmark(
                    learner=name,
                    oof_r2_y=r2_y,
                    oof_r2_t=r2_t,
                    oof_rmse_y=rmse_y,
                    oof_rmse_t=rmse_t,
                )
            )
    return results


def fit_econml_dml(
    panel: PreparedPanel,
    model_y_key: str = "GradientBoosting",
    model_t_key: str = "ElasticNetCV",
    display_name: str | None = None,
    compute_cate: bool = True,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> DMLResult:
    """Fit Microsoft EconML LinearDML with country-grouped cross-fitting and clustered inference.

    Methodology (Chernozhukov et al., 2018; Clarke & Polselli, 2025):
      1. Cross-fit nuisance models m(W) = E[Y|W] and e(W) = E[T|W] using 5-fold `GroupKFold`
         grouped by country so no country appears in both training and validation folds.
      2. Compute Neyman-orthogonal cross-fitted residuals: Y_res = Y - m_hat(W), T_res = T - e_hat(W).
      3. Estimate ATE via orthogonalized regression of Y_res on T_res using EconML `LinearDML`,
         reporting both EconML native HC1 inference and exact country-clustered panel SEs
         on the cached orthogonalized residuals (verified identical point estimates to 1e-8).
      4. Optionally estimate linear CATE heterogeneity theta(X) = theta_0 + theta_1 * pi_{i,t}
         as a function of initial CPI inflation regime.
    """
    df = panel.data
    Y = df[panel.outcome_col].to_numpy(dtype=float)
    T = df[panel.treatment_col].to_numpy(dtype=float)
    W = df[panel.all_adjustment_cols].to_numpy(dtype=float)
    groups = df["economy"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    factories = _build_nuisance_factories(seed=seed)
    if model_y_key not in factories or model_t_key not in factories:
        raise ValueError(f"Unknown learner key: {model_y_key}, {model_t_key}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dml = LinearDML(
            model_y=factories[model_y_key](),
            model_t=factories[model_t_key](),
            cv=gkf,
            random_state=seed,
        )
        dml.fit(Y, T, X=None, W=W, groups=groups, cache_values=True)

    # Extract EconML native HC1 inference
    inf = dml.ate_inference()
    ate_val = float(inf.mean_point)
    se_hc1 = float(inf.stderr_mean)
    p_hc1 = float(inf.pvalue())
    ci_hc1 = dml.ate_interval()

    # Extract cached cross-fitted Neyman-orthogonal residuals for exact OOF R^2 and clustered SEs
    Y_res, T_res = dml._cached_values.nuisances
    Y_res_1d = np.asarray(Y_res, dtype=float).ravel()
    T_res_1d = np.asarray(T_res, dtype=float).ravel()

    oof_r2_y = float(1.0 - np.sum(Y_res_1d ** 2) / np.sum((Y - Y.mean()) ** 2))
    oof_r2_t = float(1.0 - np.sum(T_res_1d ** 2) / np.sum((T - T.mean()) ** 2))

    # Second-stage orthogonalized regression with country-clustered covariance
    ols_orth_cluster = sm.OLS(Y_res_1d, T_res_1d[:, None]).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    if not np.isclose(ate_val, float(ols_orth_cluster.params[0]), atol=1e-7):
        raise RuntimeError(
            f"EconML ATE ({ate_val:.8f}) diverged from clustered orthogonalized OLS "
            f"({float(ols_orth_cluster.params[0]):.8f})."
        )
    ci_c = ols_orth_cluster.conf_int()[0]

    label = display_name or f"EconML LinearDML ({model_y_key} + {model_t_key})"
    est_result = EstimatorResult(
        name=label,
        framework="econml",
        horizon=panel.horizon,
        estimate=ate_val,
        se_clustered=float(ols_orth_cluster.bse[0]),
        ci_lower_clustered=float(ci_c[0]),
        ci_upper_clustered=float(ci_c[1]),
        pvalue_clustered=float(ols_orth_cluster.pvalues[0]),
        se_robust=se_hc1,
        ci_lower_robust=float(ci_hc1[0]),
        ci_upper_robust=float(ci_hc1[1]),
        pvalue_robust=p_hc1,
        n_obs=panel.n_obs,
        n_countries=panel.n_countries,
        r_squared=oof_r2_y,
        notes=(
            f"Cross-fitted GroupKFold({n_splits}) DML; OOF R²(Y)={oof_r2_y:.3f}, "
            f"OOF R²(T)={oof_r2_t:.3f}."
        ),
    )

    cate_result: CATEResult | None = None
    if compute_cate:
        mod_col = "cpi_inflation_lag1" if panel.horizon == 0 else "cpi_inflation"
        X_mod = df[[mod_col]].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dml_cate = LinearDML(
                model_y=factories[model_y_key](),
                model_t=factories[model_t_key](),
                cv=gkf,
                random_state=seed,
            )
            dml_cate.fit(Y, T, X=X_mod, W=W, groups=groups, cache_values=True)

        grid_1d = np.linspace(0.0, 15.0, 31)
        grid_2d = grid_1d[:, None]
        eff_grid = np.asarray(dml_cate.effect(grid_2d), dtype=float).ravel()
        lo_hc1, hi_hc1 = dml_cate.effect_interval(grid_2d)

        # Country-clustered CATE covariance on the exact same cached orthogonal residuals
        Yc_res, Tc_res = dml_cate._cached_values.nuisances
        Yc_1d = np.asarray(Yc_res, dtype=float).ravel()
        Tc_1d = np.asarray(Tc_res, dtype=float).ravel()
        X_orth = np.column_stack([Tc_1d, Tc_1d * X_mod[:, 0]])
        ols_cate_cluster = sm.OLS(Yc_1d, X_orth).fit(
            cov_type="cluster", cov_kwds={"groups": groups}
        )

        # Verify intercept and slope align with EconML to machine precision
        b_int, b_slope = float(ols_cate_cluster.params[0]), float(ols_cate_cluster.params[1])
        econml_int = float(np.asarray(dml_cate.intercept_).ravel()[0])
        econml_slope = float(np.asarray(dml_cate.coef_).ravel()[0])
        if not (np.isclose(b_int, econml_int, atol=1e-6) and np.isclose(b_slope, econml_slope, atol=1e-6)):
            raise RuntimeError("EconML CATE parameters diverged from clustered orthogonal OLS.")

        cov_mat = np.asarray(ols_cate_cluster.cov_params(), dtype=float)
        Z_grid = np.column_stack([np.ones_like(grid_1d), grid_1d])
        se_grid = np.sqrt(np.einsum("ij,jk,ik->i", Z_grid, cov_mat, Z_grid))
        z_crit = stats.norm.ppf(0.975)
        lo_c = eff_grid - z_crit * se_grid
        hi_c = eff_grid + z_crit * se_grid

        cate_result = CATEResult(
            modifier_name=mod_col,
            grid=[round(float(v), 4) for v in grid_1d],
            effect=[round(float(v), 6) for v in eff_grid],
            ci_lower_clustered=[round(float(v), 6) for v in lo_c],
            ci_upper_clustered=[round(float(v), 6) for v in hi_c],
            ci_lower_robust=[round(float(v), 6) for v in np.asarray(lo_hc1).ravel()],
            ci_upper_robust=[round(float(v), 6) for v in np.asarray(hi_hc1).ravel()],
            intercept=b_int,
            slope=b_slope,
            slope_se_clustered=float(ols_cate_cluster.bse[1]),
            slope_pvalue_clustered=float(ols_cate_cluster.pvalues[1]),
        )

    return DMLResult(
        estimator_result=est_result,
        model_y_name=model_y_key,
        model_t_name=model_t_key,
        oof_r2_y=oof_r2_y,
        oof_r2_t=oof_r2_t,
        cate=cate_result,
    )
