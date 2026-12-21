"""Publication-grade comparison plots (results.png) for causal econometrics findings."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from .models import CATEResult, EstimatorResult, NuisanceBenchmark, RefutationSummary


def create_comparison_plot(
    baseline_results: list[EstimatorResult],
    horizon_results: dict[int, dict[str, EstimatorResult]],
    cate_result: CATEResult,
    refutations: list[RefutationSummary],
    nuisance_benchmarks: list[NuisanceBenchmark],
    sample_cpi_values: np.ndarray,
    n_obs: int,
    n_countries: int,
    output_path: Path,
) -> Path:
    """Render the 2x2 publication-quality empirical comparison figure as `results.png`.

    Panels:
      (A) Baseline 1-Year Causal Effect Comparison (Forest Plot with 95% Country-Clustered CIs)
      (B) Dynamic Monetary Transmission Across Horizons h = 0, 1, 2 Years (Local Projections)
      (C) State-Dependent Disinflation: EconML LinearDML CATE Across Initial CPI Inflation
      (D) Validation Diagnostics: DoWhy Causal Refutation Suite & First-Stage ML OOF R²
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelsize": 10.0,
            "axes.titlesize": 11.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
        }
    )

    palette = {
        "naive": "#C0392B",        # Crimson (biased baseline)
        "dowhy": "#2563EB",        # Royal Steel Blue (DoWhy DAG)
        "dml_main": "#0B7A75",     # Deep Teal (EconML LinearDML primary)
        "dml_alt": "#059669",      # Emerald (EconML LinearDML tree-only)
        "neutral": "#475569",      # Slate
        "amber": "#D97706",        # Highlight / refutation accent
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # =========================================================================
    # PANEL A: Baseline Forest Plot (h = 1 year: Delta r_{i,t} -> pi_{i,t+1})
    # =========================================================================
    y_pos = np.arange(len(baseline_results))[::-1]
    color_cycle = [palette["naive"], palette["dowhy"], palette["dml_main"], palette["dml_alt"]]
    short_labels = [
        "Naive OLS\n(statsmodels)",
        "DoWhy Causal DAG\n(Linear Backdoor + CRE)",
        "EconML LinearDML\n(GBR + ElasticNet)",
        "EconML LinearDML\n(GBR + GBR)",
    ]

    ax_a.axvline(0.0, color="#1E293B", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax_a.axvspan(-0.22, 0.0, color="#F0FDFA", alpha=0.45, zorder=0)
    ax_a.axvspan(0.0, 0.14, color="#FEF2F2", alpha=0.35, zorder=0)

    for idx, (res, y_i, col) in enumerate(zip(baseline_results, y_pos, color_cycle)):
        err_lo = res.estimate - res.ci_lower_clustered
        err_hi = res.ci_upper_clustered - res.estimate
        ax_a.errorbar(
            res.estimate,
            y_i,
            xerr=[[err_lo], [err_hi]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.6,
            capsize=5.5,
            capthick=2.0,
            markersize=8.5,
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=4,
        )
        sig_star = "***" if res.pvalue_clustered < 0.001 else ("**" if res.pvalue_clustered < 0.01 else ("*" if res.pvalue_clustered < 0.05 else ""))
        label_txt = (
            f"{res.estimate:+.3f}{sig_star}  "
            f"[{res.ci_lower_clustered:+.3f}, {res.ci_upper_clustered:+.3f}]"
        )
        ax_a.text(
            res.estimate,
            y_i + 0.25,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=col,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(short_labels[: len(baseline_results)], fontweight="bold", color="#0F172A")
    ax_a.set_xlim(-0.20, 0.12)
    ax_a.set_ylim(-0.65, len(baseline_results) - 0.3)
    ax_a.set_xlabel("Effect of +1 pp Real Rate Hike on CPI Inflation at $t+1$ (pp)", fontweight="bold")
    ax_a.set_title("A. Baseline Causal Effect Comparison ($h = 1$ Year)", fontweight="bold", loc="left", pad=10)
    ax_a.grid(axis="x", linestyle=":", alpha=0.65, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Bias-reduction callout box
    naive_est = baseline_results[0].estimate
    dml_est = baseline_results[2].estimate
    bias_share = (1.0 - abs(dml_est) / abs(naive_est)) * 100.0 if abs(naive_est) > 1e-9 else 0.0
    ax_a.text(
        -0.193,
        -0.52,
        f"Disinflationary region (< 0)   |   Causal ID removes ~{bias_share:.0f}% of Naive OLS magnitude (Fisher/OVB bias)",
        fontsize=7.9,
        color="#334155",
        style="italic",
    )

    # =========================================================================
    # PANEL B: Dynamic Horizons h = 0, 1, 2 (Local Projections Comparison)
    # =========================================================================
    horizons = sorted(horizon_results.keys())
    x_base = np.arange(len(horizons), dtype=float)
    offsets = {"naive": -0.17, "dowhy": 0.0, "dml": 0.17}
    series_meta = [
        ("naive", "Naive OLS (statsmodels)", palette["naive"], "s"),
        ("dowhy", "DoWhy Causal DAG (Backdoor)", palette["dowhy"], "^"),
        ("dml", "EconML LinearDML (GBR + ElasticNet)", palette["dml_main"], "o"),
    ]

    ax_b.axhline(0.0, color="#1E293B", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax_b.axvspan(-0.42, 0.42, color="#FFF7ED", alpha=0.65, zorder=0)

    for key, lbl, col, marker in series_meta:
        xs = x_base + offsets[key]
        ys = np.array([horizon_results[h][key].estimate for h in horizons])
        ylo = np.array([horizon_results[h][key].estimate - horizon_results[h][key].ci_lower_clustered for h in horizons])
        yhi = np.array([horizon_results[h][key].ci_upper_clustered - horizon_results[h][key].estimate for h in horizons])

        ax_b.plot(xs, ys, color=col, linewidth=1.6, alpha=0.55, linestyle="-", zorder=2)
        ax_b.errorbar(
            xs,
            ys,
            yerr=[ylo, yhi],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=2.1,
            capsize=4.5,
            capthick=1.6,
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=0.9,
            label=lbl,
            zorder=4,
        )

    ax_b.text(
        0.0,
        0.088,
        "Ex-Post Fisher\nSimultaneity ($h=0$)",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#9A3412",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFEDD5", edgecolor="#FDBA74", lw=0.8),
    )

    ax_b.set_xticks(x_base)
    ax_b.set_xticklabels(
        ["$h = 0$ yr\n(Contemporaneous)", "$h = 1$ yr\n(Baseline Lag)", "$h = 2$ yr\n(Delayed Lag)"],
        fontweight="bold",
        color="#0F172A",
    )
    ax_b.set_ylim(-0.34, 0.11)
    ax_b.set_ylabel("CPI Inflation Response per +1 pp Real Rate Hike (pp)", fontweight="bold")
    ax_b.set_title("B. Dynamic Transmission Horizons ($h = 0, 1, 2$ Years)", fontweight="bold", loc="left", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.65, color="#CBD5E1")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL C: State-Dependent CATE by Initial CPI Inflation (EconML LinearDML)
    # =========================================================================
    grid = np.asarray(cate_result.grid)
    eff = np.asarray(cate_result.effect)
    lo_c = np.asarray(cate_result.ci_lower_clustered)
    hi_c = np.asarray(cate_result.ci_upper_clustered)
    lo_r = np.asarray(cate_result.ci_lower_robust)
    hi_r = np.asarray(cate_result.ci_upper_robust)

    ax_c.axhline(0.0, color="#1E293B", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
    ax_c.axvspan(0.0, 3.0, color="#F1F5F9", alpha=0.7, zorder=0)
    ax_c.axvspan(6.0, 15.0, color="#ECFDF5", alpha=0.45, zorder=0)

    # Twin axis for empirical density histogram of initial CPI inflation
    ax_c_hist = ax_c.twinx()
    clipped_cpi = sample_cpi_values[(sample_cpi_values >= 0.0) & (sample_cpi_values <= 15.0)]
    ax_c_hist.hist(
        clipped_cpi,
        bins=24,
        color="#94A3B8",
        alpha=0.22,
        edgecolor="none",
        zorder=1,
    )
    ax_c_hist.set_ylim(0, len(clipped_cpi) * 0.65)
    ax_c_hist.set_yticks([])
    ax_c_hist.spines["top"].set_visible(False)
    ax_c_hist.spines["right"].set_visible(False)

    ax_c.fill_between(
        grid, lo_c, hi_c, color=palette["dml_main"], alpha=0.18,
        label="95% Country-Clustered CI", zorder=3,
    )
    ax_c.fill_between(
        grid, lo_r, hi_r, color=palette["dml_main"], alpha=0.12,
        linestyle=":", label="95% HC1 Robust CI (EconML)", zorder=3,
    )
    ax_c.plot(
        grid, eff, color=palette["dml_main"], linewidth=2.6,
        label="LinearDML CATE $\\hat{\\theta}(\\pi_{i,t})$", zorder=5,
    )

    # Annotate key points on the CATE trajectory
    for target_pi in (2.0, 10.0):
        idx_pt = int(np.argmin(np.abs(grid - target_pi)))
        ax_c.scatter([grid[idx_pt]], [eff[idx_pt]], color=palette["dml_main"], s=45, zorder=6)
        ax_c.annotate(
            f"$\\pi_t={grid[idx_pt]:.0f}\\%$: {eff[idx_pt]:+.3f}",
            xy=(grid[idx_pt], eff[idx_pt]),
            xytext=(grid[idx_pt] + 0.6, eff[idx_pt] + (0.042 if target_pi < 5 else 0.055)),
            fontsize=8.3,
            fontweight="bold",
            color="#065F46",
            arrowprops=dict(arrowstyle="->", color="#0B7A75", lw=1.0),
            zorder=7,
        )

    ax_c.text(1.5, -0.215, "Low / Anchored\n(< 3% CPI)", ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")
    ax_c.text(10.5, -0.215, "Elevated Inflation Regime (> 6% CPI)\n(Steeper Disinflationary Slope)", ha="center", va="bottom", fontsize=8.0, color="#065F46", style="italic")

    ax_c.set_xlim(0.0, 15.0)
    ax_c.set_ylim(-0.23, 0.13)
    ax_c.set_xlabel("Initial CPI Inflation Regime $\\pi_{i,t}$ (Annual %)", fontweight="bold")
    ax_c.set_ylabel("CATE on $\\pi_{i,t+1}$ per +1 pp Real Rate Hike (pp)", fontweight="bold")
    ax_c.set_title("C. Heterogeneous Effect Across Inflation Regimes (EconML CATE)", fontweight="bold", loc="left", pad=10)
    ax_c.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL D: Validation Diagnostics (First-Stage OOF R^2 + DoWhy Refutations)
    # =========================================================================
    # Clean grouped horizontal bar chart of GroupKFold OOF R^2 comparing Linear vs Tree Nuisance Models
    # plus a crisp embedded DoWhy Refutation summary box!
    learners = [b.learner for b in nuisance_benchmarks]
    r2_y = [b.oof_r2_y for b in nuisance_benchmarks]
    r2_t = [b.oof_r2_t for b in nuisance_benchmarks]

    y_idx = np.arange(len(learners))
    bar_h = 0.36

    bars_y = ax_d.barh(
        y_idx + bar_h / 2, r2_y, height=bar_h, color=palette["dml_main"], alpha=0.90,
        label="Outcome Model $E[\\pi_{i,t+1} \\mid W]$",
    )
    bars_t = ax_d.barh(
        y_idx - bar_h / 2, r2_t, height=bar_h, color="#60A5FA", alpha=0.90,
        label="Treatment Model $E[\\Delta r_{i,t} \\mid W]$",
    )

    for b in bars_y:
        w = b.get_width()
        ax_d.text(w + 0.012, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", ha="left", fontsize=8.1, color="#065F46", fontweight="bold")
    for b in bars_t:
        w = b.get_width()
        ax_d.text(w + 0.012, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", ha="left", fontsize=8.1, color="#1D4ED8")

    ax_d.set_yticks(y_idx)
    ax_d.set_yticklabels(learners, fontweight="bold", color="#0F172A")
    ax_d.set_xlim(0.0, 0.92)
    ax_d.set_xlabel("Country-Grouped 5-Fold Out-of-Fold $R^2$ (Zero Country Leakage)", fontweight="bold")
    ax_d.set_title("D. DML First-Stage Nuisance $R^2$ & DoWhy Refutation Summary", fontweight="bold", loc="left", pad=10)
    ax_d.grid(axis="x", linestyle=":", alpha=0.65, color="#CBD5E1")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # Clean inset box summarizing DoWhy Refutation Stress Tests
    ref_lines = ["DoWhy DAG Refutation Checks (50 sims):"]
    for ref in refutations:
        status = "PASS" if ref.passed else "CHECK"
        p_txt = f"p={ref.p_value:.2f}" if ref.p_value is not None else "n/a"
        ref_lines.append(f"  • {ref.label}: {ref.new_effect:+.4f} ({p_txt}) [{status}]")
    ax_d.text(
        0.02,
        0.97,
        "\n".join(ref_lines),
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        color="#1E293B",
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95, lw=0.9),
    )
    ax_d.set_ylim(-0.6, len(learners) + 1.55)

    # =========================================================================
    # Global Title & Footer
    # =========================================================================
    fig.suptitle(
        "Causal Impact of Real Interest Rate Hikes on CPI Inflation (2010–2024 World Bank Panel)",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.948,
        f"Naive OLS (statsmodels) vs. DoWhy Structural Causal DAG vs. Microsoft EconML LinearDML  |  "
        f"Baseline Panel: N = {n_obs:,} Country-Years across {n_countries} Sovereign Economies (95% Country-Clustered CIs)",
        ha="center",
        fontsize=9.8,
        color="#475569",
    )
    fig.text(
        0.5,
        0.008,
        "Source: Author calculations using World Bank World Development Indicators (wbgapi, 2010–2024). "
        "Confounders: current CPI inflation, lagged real rate, GDP growth, unemployment, broad money growth, FX depreciation, "
        "log GDP/capita, current account, private credit, Mundlak CRE country means, and Year FE. * p<0.05, ** p<0.01, *** p<0.001.",
        ha="center",
        fontsize=8.0,
        color="#64748B",
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.028, 1.0, 0.935])
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
