"""Formal Structural Causal DAG construction (DoWhy DOT) and publication diagram renderer."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx

from .preprocessing import PreparedPanel


def build_causal_nx_graph(panel: PreparedPanel) -> nx.DiGraph:
    """Construct the formal open-economy New Keynesian causal DAG as a NetworkX DiGraph.

    Encodes the Christiano-Eichenbaum-Evans (1999, 2005) recursive identification
    structure for monetary policy transmission:
      - Macro state variables W_t drive both central bank real-rate policy (Taylor rule
        reaction function + ex-post Fisher channel + rate inertia) and future CPI inflation
        (persistence, Phillips curve demand/labor slack, monetary expansion, FX pass-through).
      - Structural inter-macro edges link real activity, external balance, and prices.
      - Mundlak Correlated Random Effects (cre_*) absorb time-invariant country heterogeneity.
      - Year fixed effects (yr_*) absorb global shocks (commodity cycles, COVID-19, 2022 surge).
      - The target causal edge is `real_rate_hike -> outcome_col`.
    """
    t_node = panel.treatment_col
    y_node = panel.outcome_col
    cpi_node = "cpi_inflation_lag1" if panel.horizon == 0 else "cpi_inflation"

    edges: list[tuple[str, str]] = [
        # Target causal relationship: monetary policy transmission
        (t_node, y_node),
    ]

    # Structural inter-macro causal pathways among core observed variables
    present = set(panel.core_confounders)
    structural_links = [
        ("gdp_growth", cpi_node),
        ("unemployment", cpi_node),
        ("broad_money_growth", cpi_node),
        ("fx_depreciation", cpi_node),
        ("current_account_gdp", "fx_depreciation"),
        ("log_gdp_per_capita", "private_credit_gdp"),
        ("log_gdp_per_capita", "unemployment"),
        ("private_credit_gdp", "gdp_growth"),
    ]
    for src, dst in structural_links:
        if src in present and dst in present and src != dst:
            edges.append((src, dst))

    # Backdoor confounding edges from every adjustment variable to both T and Y
    for node in panel.all_adjustment_cols:
        edges.append((node, t_node))
        edges.append((node, y_node))

    dag = nx.DiGraph(edges)
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Constructed causal graph contains a cycle and is not a valid DAG.")
    return dag


def build_dowhy_dot_graph(panel: PreparedPanel) -> str:
    """Serialize the formal causal DAG in Graphviz DOT syntax for inspection/export."""
    dag = build_causal_nx_graph(panel)
    edge_lines = [f"    {src} -> {dst};" for src, dst in dag.edges()]
    return "digraph {\n" + "\n".join(edge_lines) + "\n}"


def render_causal_dag_figure(output_path: Path) -> Path:
    """Render a clean, publication-ready conceptual diagram of the macro causal DAG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.0, 6.8), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Box definitions: (x_center, y_center, width, height, label, facecolor, edgecolor, textcolor)
    nodes = {
        "global": (
            6.0, 6.25, 4.4, 0.95,
            "Global Macro Shocks ($\\lambda_t$: Year FE)\n2014–16 Oil Slump · COVID-19 · 2021–23 Surge",
            "#EEF2F7", "#4A6FA5", "#1B365D",
        ),
        "cre": (
            2.1, 4.35, 3.6, 1.05,
            "Country Heterogeneity ($\\alpha_i$)\nMundlak CRE Time-Means\n(Institutions, Credibility, Regime)",
            "#EEF2F7", "#4A6FA5", "#1B365D",
        ),
        "macro": (
            6.0, 4.35, 3.8, 1.25,
            "Macro Confounders ($W_{i,t}$)\nGDP Growth · Unemployment · M2\nFX Depr. · Credit · Current Acct.\nLog GDP/cap · Lagged Rate $r_{i,t-1}$",
            "#F5F7FA", "#2E5B88", "#1B365D",
        ),
        "cpi_t": (
            9.9, 4.35, 3.5, 1.05,
            "Current CPI Inflation ($\\pi_{i,t}$)\nTaylor-Rule Input & Ex-Post\nFisher Mechanical Channel",
            "#FEF3C7", "#D97706", "#78350F",
        ),
        "treat": (
            3.2, 1.45, 3.8, 1.25,
            "Treatment ($T_{i,t}$)\nReal Interest Rate Hike\n$\\Delta r_{i,t} = r_{i,t} - r_{i,t-1}$ (pp)",
            "#E0F2FE", "#0284C7", "#0C4A6E",
        ),
        "outcome": (
            8.8, 1.45, 3.8, 1.25,
            "Outcome ($Y_{i,t+h}$)\nFuture CPI Inflation\n$\\pi_{i,t+1}$ (Baseline), $\\pi_{i,t+2}$",
            "#DCFCE7", "#0B7A75", "#064E3B",
        ),
    }

    for _, (cx, cy, w, h, label, fc, ec, tc) in nodes.items():
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            cx, cy, label,
            ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=tc,
            linespacing=1.28, zorder=4,
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        color: str = "#64748B",
        lw: float = 1.6,
        rad: float = 0.0,
        ls: str = "-",
        zorder: int = 2,
    ) -> None:
        arrow = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=7.5,head_width=4.5",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
        ax.add_patch(arrow)

    # Global shocks -> macro, cpi_t, treat, outcome
    draw_arrow((6.0, 5.75), (6.0, 5.02), color="#4A6FA5", lw=1.4)
    draw_arrow((7.6, 5.75), (9.5, 4.92), color="#4A6FA5", lw=1.4, rad=-0.08)
    draw_arrow((4.2, 5.75), (2.4, 2.13), color="#4A6FA5", lw=1.3, rad=0.22, ls="--")
    draw_arrow((7.8, 5.75), (9.8, 2.13), color="#4A6FA5", lw=1.3, rad=-0.22, ls="--")

    # Country CRE -> macro, treat, outcome
    draw_arrow((3.93, 4.35), (4.06, 4.35), color="#4A6FA5", lw=1.4)
    draw_arrow((2.1, 3.80), (2.8, 2.13), color="#4A6FA5", lw=1.5, rad=0.08)
    draw_arrow((2.8, 3.80), (7.6, 2.13), color="#4A6FA5", lw=1.3, rad=0.14, ls="--")

    # Macro confounders -> cpi_t, treat, outcome
    draw_arrow((7.93, 4.35), (8.10, 4.35), color="#2E5B88", lw=1.6)
    draw_arrow((5.3, 3.69), (3.7, 2.13), color="#2E5B88", lw=1.7, rad=0.06)
    draw_arrow((6.7, 3.69), (8.3, 2.13), color="#2E5B88", lw=1.7, rad=-0.06)

    # Current CPI inflation -> treat (Taylor rule + Fisher) and outcome (persistence)
    draw_arrow((8.9, 3.80), (4.3, 2.13), color="#D97706", lw=1.9, rad=-0.10)
    draw_arrow((9.9, 3.80), (9.2, 2.13), color="#D97706", lw=1.9, rad=-0.06)

    # Primary Causal Effect: Treatment -> Outcome
    draw_arrow((5.15, 1.45), (6.85, 1.45), color="#0B7A75", lw=3.0, zorder=5)
    ax.text(
        6.0, 2.28,
        "Causal Effect $\\tau$ (ATE / CATE)\nMonetary Policy Transmission",
        ha="center", va="bottom",
        fontsize=9.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#0B7A75", lw=1.0),
        zorder=6,
    )

    # Annotations for confounding pathways
    ax.text(
        6.6, 3.03,
        "Backdoor Path: Taylor Rule &\nEx-Post Fisher Carryover",
        ha="center", va="center",
        fontsize=8.2, style="italic", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#F59E0B", alpha=0.92, lw=0.8),
        zorder=6,
    )
    ax.text(
        10.35, 2.95,
        "Inflation\nPersistence",
        ha="center", va="center",
        fontsize=8.2, style="italic", color="#92400E",
    )

    ax.text(
        6.0, 6.95,
        "Structural Causal DAG: Real Interest Rate Hikes and CPI Inflation (2010–2024)",
        ha="center", va="center",
        fontsize=13.0, fontweight="bold", color="#0F172A",
    )
    ax.text(
        6.0, 0.35,
        "Identification Strategy: Recursive Backdoor Adjustment (Christiano–Eichenbaum–Evans, 1999/2005) blocking all backdoor paths via\n"
        "$\\{W_{i,t},\\; \\pi_{i,t},\\; r_{i,t-1},\\; \\mathrm{Mundlak\\;CRE}\\; \\alpha_i,\\; \\mathrm{Year\\;FE}\\; \\lambda_t\\}$. Dashed edges denote direct global/structural confounding channels.",
        ha="center", va="center",
        fontsize=8.5, color="#475569",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
