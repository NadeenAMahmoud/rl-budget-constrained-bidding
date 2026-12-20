"""Reusable publication-style plotting utilities for validation and test evaluation.

All functions save crisp PNG figures to disk and close figures cleanly so they
work in headless CLI scripts, CI tests, and Kaggle notebooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_LABELS = {
    "fixed": "Fixed",
    "value_proportional": "Value-Prop",
    "pid": "PID",
    "lp_pacing": "LP Pacing",
    "contextual_bandit": "LinUCB",
    "online_rl": "SAC (Online)",
    "offline_rl": "CQL (Offline)",
}

BUDGET_ORDER = ["low", "medium", "high"]
BUDGET_LABELS = {"low": "Low (0.5x)", "medium": "Medium (1.0x)", "high": "High (2.0x)"}


def _prepare_output(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def plot_metric_by_budget(
    summary_df: pd.DataFrame,
    metric_prefix: str = "total_conversions",
    stat: str = "iqm",
    title: str | None = None,
    ylabel: str = "Conversions",
    output_path: str | Path = "results/figures/metric_by_budget.png",
) -> Path:
    """Grouped bar chart with bootstrap 95% CI error bars across budget levels."""
    out = _prepare_output(output_path)
    df = summary_df.copy()
    val_col = f"{metric_prefix}_{stat}"
    lo_col = f"{val_col}_ci_low"
    hi_col = f"{val_col}_ci_high"

    budgets = [b for b in BUDGET_ORDER if b in df["budget_level"].unique()]
    methods = sorted(df["method"].unique())

    x = np.arange(len(budgets))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, method in enumerate(methods):
        part = df[df["method"] == method].set_index("budget_level")
        vals = np.array([part.loc[b, val_col] if b in part.index else np.nan for b in budgets], dtype=float)
        if lo_col in part.columns and hi_col in part.columns:
            lo = np.array([part.loc[b, lo_col] if b in part.index else np.nan for b in budgets], dtype=float)
            hi = np.array([part.loc[b, hi_col] if b in part.index else np.nan for b in budgets], dtype=float)
            yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
        else:
            yerr = None
        offset = (i - (len(methods) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, yerr=yerr, capsize=3, label=_method_label(method), alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([BUDGET_LABELS.get(b, b) for b in budgets])
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{ylabel} ({stat.upper()} with 95% Bootstrap CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=min(len(methods), 4), loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_cpa_vs_conversions(
    summary_df: pd.DataFrame,
    title: str = "Aggregate CPA vs. Mean Conversions (by Budget)",
    output_path: str | Path = "results/figures/cpa_vs_conversions.png",
) -> Path:
    """Scatter panels showing the efficiency (CPA) vs. volume (conversions) trade-off."""
    out = _prepare_output(output_path)
    budgets = [b for b in BUDGET_ORDER if b in summary_df["budget_level"].unique()]
    fig, axes = plt.subplots(1, max(len(budgets), 1), figsize=(4.3 * max(len(budgets), 1), 4.0), squeeze=False)
    methods = sorted(summary_df["method"].unique())
    cmap = plt.get_cmap("tab10")

    for col_idx, budget in enumerate(budgets):
        ax = axes[0, col_idx]
        sub = summary_df[summary_df["budget_level"] == budget]
        for m_idx, method in enumerate(methods):
            row = sub[sub["method"] == method]
            if row.empty:
                continue
            ax.scatter(
                row["aggregate_cpa"],
                row["total_conversions_mean"],
                s=90,
                color=cmap(m_idx % 10),
                label=_method_label(method),
                zorder=3,
            )
            for _, r in row.iterrows():
                ax.annotate(
                    _method_label(method),
                    (r["aggregate_cpa"], r["total_conversions_mean"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                )
        ax.set_title(BUDGET_LABELS.get(budget, budget))
        ax.set_xlabel("Aggregate CPA (lower is better)")
        if col_idx == 0:
            ax.set_ylabel("Mean Conversions (higher is better)")
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_utilization_and_violations(
    summary_df: pd.DataFrame,
    title: str = "Budget Utilization & CPA Violation Rate",
    output_path: str | Path = "results/figures/utilization_violations.png",
) -> Path:
    """Two-panel chart comparing budget utilization and CPA violation rate."""
    out = _prepare_output(output_path)
    budgets = [b for b in BUDGET_ORDER if b in summary_df["budget_level"].unique()]
    methods = sorted(summary_df["method"].unique())
    x = np.arange(len(budgets))
    width = 0.8 / max(len(methods), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, method in enumerate(methods):
        part = summary_df[summary_df["method"] == method].set_index("budget_level")
        offset = (i - (len(methods) - 1) / 2.0) * width
        util = [part.loc[b, "budget_utilization_mean"] if b in part.index else np.nan for b in budgets]
        ax1.bar(x + offset, util, width, label=_method_label(method), alpha=0.9)
        if "cpa_violation_rate" in part.columns:
            cpa_v = [part.loc[b, "cpa_violation_rate"] if b in part.index else np.nan for b in budgets]
            ax2.bar(x + offset, cpa_v, width, label=_method_label(method), alpha=0.9)

    ax1.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([BUDGET_LABELS.get(b, b) for b in budgets])
    ax1.set_ylabel("Mean Budget Utilization")
    ax1.set_ylim(0, 1.1)
    ax1.set_title("Budget Utilization")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.set_xticks(x)
    ax2.set_xticklabels([BUDGET_LABELS.get(b, b) for b in budgets])
    ax2.set_ylabel("CPA Violation Rate")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("CPA Constraint Violation Rate")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 5), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, y=1.09)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_state_ablation(
    ablation_df: pd.DataFrame,
    metric_col: str = "total_conversions_mean",
    title: str = "State Ablation: Full vs. No-Budget Features (Medium / Shaped)",
    output_path: str | Path = "results/figures/state_ablation.png",
) -> Path:
    """Compare full-state vs. no-budget-feature RL models on medium/shaped runs."""
    out = _prepare_output(output_path)
    methods = sorted(ablation_df["method"].unique())
    x = np.arange(len(methods))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for i, variant in enumerate(("full", "no_budget")):
        part = ablation_df[ablation_df["state_variant"] == variant].set_index("method")
        vals = [part.loc[m, metric_col] if m in part.index else np.nan for m in methods]
        std_col = metric_col.replace("_mean", "_std")
        yerr = [part.loc[m, std_col] if (m in part.index and std_col in part.columns) else 0.0 for m in methods]
        label = "Full state (11 feat.)" if variant == "full" else "No budget features (8 feat.)"
        ax.bar(x + (i - 0.5) * width, vals, width, yerr=yerr, capsize=4, label=label, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([_method_label(m) for m in methods])
    ax.set_ylabel("Mean Conversions (3 seeds ± SD)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_tuning_curves(
    tuning_df: pd.DataFrame,
    method: str,
    x_col: str,
    y_col: str = "total_conversions",
    title: str | None = None,
    output_path: str | Path = "results/figures/tuning_curve.png",
) -> Path:
    """Plot validation tuning curve across candidate hyperparameters by budget level."""
    out = _prepare_output(output_path)
    sub = tuning_df.copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for budget in [b for b in BUDGET_ORDER if b in sub["budget_level"].unique()]:
        part = sub[sub["budget_level"] == budget].sort_values(x_col)
        ax.plot(part[x_col], part[y_col], marker="o", label=BUDGET_LABELS.get(budget, budget))
    ax.set_xlabel(x_col)
    ax.set_ylabel(f"Validation {y_col}")
    ax.set_title(title or f"{_method_label(method)} Validation Tuning")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
