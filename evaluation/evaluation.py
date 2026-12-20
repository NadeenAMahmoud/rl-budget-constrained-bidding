"""Shared evaluation pipeline and statistical analysis utilities.

All metric functions work with per-episode evaluation tables following the
schema established in the shared auction environment (e.g., ``total_spend``,
``total_conversions``, ``budget``, ``budget_utilization``, ``cpa``,
``cpa_violation``, ``hard_budget_violation``, ``score``).
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "period",
    "advertiser",
    "budget",
    "total_spend",
    "total_conversions",
    "budget_utilization",
    "hard_budget_violation",
)


def _clean_finite_array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    return arr[np.isfinite(arr)]


def interquartile_mean(values: Iterable[float]) -> float:
    """Compute the continuous-boundary Interquartile Mean (IQM).

    Drops the bottom 25% and top 25% of sorted values using exact fractional
    overlap weights over ``[0.25 * n, 0.75 * n]`` (matching RLiable), so the
    statistic behaves smoothly even for small sample sizes such as ``n = 5``
    random seeds.
    """
    arr = np.sort(_clean_finite_array(values))
    n = len(arr)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(arr[0])

    lower = 0.25 * n
    upper = 0.75 * n
    indices = np.arange(n, dtype=np.float64)
    weights = np.clip(np.minimum(indices + 1.0, upper) - np.maximum(indices, lower), 0.0, 1.0)
    return float(np.sum(weights * arr) / (0.5 * n))


def bootstrap_ci(
    values: Iterable[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a point estimate and percentile bootstrap confidence interval.

    Returns ``(point_estimate, ci_low, ci_high)``.
    """
    arr = _clean_finite_array(values)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))

    point = float(stat_fn(arr))
    if n == 1:
        return (point, point, point)

    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = arr[idx]

    if stat_fn is np.mean:
        boot_stats = samples.mean(axis=1)
    elif stat_fn is np.median:
        boot_stats = np.median(samples, axis=1)
    else:
        boot_stats = np.array([stat_fn(row) for row in samples], dtype=np.float64)

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (point, float(ci_low), float(ci_high))


DEFAULT_RUN_ID_COLS: tuple[str, ...] = ("method", "budget_level", "reward_type", "seed")


def validate_episode_results(
    df: pd.DataFrame,
    required_columns: Sequence[str] = DEFAULT_REQUIRED_COLUMNS,
    group_cols: Sequence[str] = (),
    episode_id_cols: Sequence[str] = ("period", "advertiser"),
    run_id_cols: Sequence[str] = DEFAULT_RUN_ID_COLS,
) -> dict[str, object]:
    """Validate an episode-level results DataFrame before summarizing.

    Checks schema completeness, missing/non-finite numeric values, negative
    spend or conversions, duplicate episode keys within a run, and hard budget
    violations. Raises ``ValueError`` on structural or invalid-data errors and
    returns a diagnostics dictionary.
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if len(df) == 0:
        raise ValueError("Episode results DataFrame is empty.")

    numeric_cols = [
        col
        for col in ("budget", "total_spend", "total_conversions", "budget_utilization")
        if col in df.columns
    ]
    non_finite_counts = {
        col: int((~np.isfinite(df[col].to_numpy(dtype=np.float64))).sum()) for col in numeric_cols
    }
    bad_numeric = {k: v for k, v in non_finite_counts.items() if v > 0}
    if bad_numeric:
        raise ValueError(f"Non-finite values found in columns: {bad_numeric}")

    if (df["total_spend"] < -1e-9).any():
        raise ValueError("Negative total_spend detected.")
    if (df["total_conversions"] < -1e-9).any():
        raise ValueError("Negative total_conversions detected.")

    key_candidates = list(group_cols) + [c for c in run_id_cols if c in df.columns] + [
        c for c in episode_id_cols if c in df.columns
    ]
    key_cols = list(dict.fromkeys(key_candidates))
    duplicate_count = int(df.duplicated(subset=key_cols).sum()) if key_cols else 0
    if duplicate_count > 0:
        raise ValueError(f"Found {duplicate_count} duplicate episode rows for keys {key_cols}.")

    hard_violations = int(df["hard_budget_violation"].astype(bool).sum())
    max_overspend = float(df["overspend"].max()) if "overspend" in df.columns else float("nan")

    return {
        "rows": int(len(df)),
        "hard_budget_violations": hard_violations,
        "max_overspend": max_overspend,
        "key_cols_checked": key_cols,
    }


def _summarize_single_group(
    group_df: pd.DataFrame,
    primary_metric: str,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float | int]:
    values = group_df[primary_metric].to_numpy(dtype=np.float64)
    mean_val, mean_lo, mean_hi = bootstrap_ci(
        values, stat_fn=np.mean, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
    )
    iqm_val, iqm_lo, iqm_hi = bootstrap_ci(
        values,
        stat_fn=interquartile_mean,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )

    total_conv = float(group_df["total_conversions"].sum())
    total_spend = float(group_df["total_spend"].sum())

    row: dict[str, float | int] = {
        "episodes": int(len(group_df)),
        f"{primary_metric}_mean": mean_val,
        f"{primary_metric}_mean_ci_low": mean_lo,
        f"{primary_metric}_mean_ci_high": mean_hi,
        f"{primary_metric}_iqm": iqm_val,
        f"{primary_metric}_iqm_ci_low": iqm_lo,
        f"{primary_metric}_iqm_ci_high": iqm_hi,
        "total_conversions_mean": float(group_df["total_conversions"].mean()),
        "total_spend_mean": float(group_df["total_spend"].mean()),
        "budget_utilization_mean": float(group_df["budget_utilization"].mean()),
        "aggregate_cpa": total_spend / total_conv if total_conv > 0 else float("nan"),
        "hard_budget_violations": int(group_df["hard_budget_violation"].astype(bool).sum()),
    }

    if "total_expected_conversions" in group_df.columns:
        row["total_expected_conversions_mean"] = float(group_df["total_expected_conversions"].mean())
    if "cpa_violation" in group_df.columns:
        row["cpa_violation_rate"] = float(group_df["cpa_violation"].astype(float).mean())
    if "score" in group_df.columns:
        row["score_mean"] = float(group_df["score"].mean())
        row["score_iqm"] = interquartile_mean(group_df["score"].to_numpy(dtype=np.float64))
    value_col = "total_conversion_value" if "total_conversion_value" in group_df.columns else (
        "conversion_value" if "conversion_value" in group_df.columns else None
    )
    if value_col is not None:
        total_value = float(group_df[value_col].sum())
        row["conversion_value_mean"] = float(group_df[value_col].mean())
        row["aggregate_roas"] = total_value / total_spend if total_spend > 0 else float("nan")

    return row


def summarize_episodes(
    df: pd.DataFrame,
    group_cols: Sequence[str] = (),
    primary_metric: str = "total_conversions",
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Summarize episode-level evaluation results across groups.

    Computes mean, IQM, bootstrap 95% confidence intervals for ``primary_metric``,
    spend, budget utilization, aggregate CPA, and budget/CPA violation rates.
    """
    validate_episode_results(df, group_cols=group_cols)
    if primary_metric not in df.columns:
        raise ValueError(f"primary_metric '{primary_metric}' not found in DataFrame.")

    if not group_cols:
        return pd.DataFrame([_summarize_single_group(df, primary_metric, n_resamples, confidence_level, seed)])

    rows = []
    for keys, part in df.groupby(list(group_cols), sort=True, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        summary = dict(zip(group_cols, key_tuple))
        summary.update(_summarize_single_group(part, primary_metric, n_resamples, confidence_level, seed))
        rows.append(summary)
    return pd.DataFrame(rows)


def aggregate_seed_runs(
    df: pd.DataFrame,
    run_group_cols: Sequence[str] = ("method", "budget_level", "reward_type"),
    seed_col: str = "seed",
    metric_col: str = "total_conversions",
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregate multi-seed RL runs without episode-level pseudoreplication.

    Step 1 averages ``metric_col`` over all test episodes for each individual
    ``(*run_group_cols, seed_col)`` run.
    Step 2 computes mean, standard deviation, IQM, and bootstrap 95% CIs across
    the resulting seed-level scores (e.g., ``n = 3`` seeds in the revised scope;
    note limited statistical power compared with the original 5-seed plan).
    """
    required = list(run_group_cols) + [seed_col, metric_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for seed aggregation: {missing}")

    per_seed = (
        df.groupby(list(run_group_cols) + [seed_col], sort=True, dropna=False)[metric_col]
        .mean()
        .reset_index()
    )

    rows = []
    for keys, part in per_seed.groupby(list(run_group_cols), sort=True, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        vals = part[metric_col].to_numpy(dtype=np.float64)
        mean_val, mean_lo, mean_hi = bootstrap_ci(
            vals, stat_fn=np.mean, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
        )
        iqm_val, iqm_lo, iqm_hi = bootstrap_ci(
            vals,
            stat_fn=interquartile_mean,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        row = dict(zip(run_group_cols, key_tuple))
        row.update(
            {
                "n_seeds": int(len(vals)),
                f"{metric_col}_mean": mean_val,
                f"{metric_col}_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                f"{metric_col}_mean_ci_low": mean_lo,
                f"{metric_col}_mean_ci_high": mean_hi,
                f"{metric_col}_iqm": iqm_val,
                f"{metric_col}_iqm_ci_low": iqm_lo,
                f"{metric_col}_iqm_ci_high": iqm_hi,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def compare_methods_paired(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str = "total_conversions",
    id_cols: Sequence[str] = ("period", "advertiser"),
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compare two methods on the exact same test episodes using paired statistics.

    Aligns both tables on ``id_cols``, checks that the episode sets match
    one-to-one, and reports mean/IQM difference (``A - B``), paired bootstrap
    95% CI of the mean difference, win/tie/loss counts, and two-sided Wilcoxon
    signed-rank p-value.
    """
    for name, frame in (("df_a", df_a), ("df_b", df_b)):
        missing = [c for c in list(id_cols) + [metric] if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")
        if frame.duplicated(subset=list(id_cols)).any():
            raise ValueError(f"{name} contains duplicate episode keys {list(id_cols)}.")

    merged = pd.merge(
        df_a[list(id_cols) + [metric]],
        df_b[list(id_cols) + [metric]],
        on=list(id_cols),
        how="outer",
        suffixes=("_a", "_b"),
        indicator=True,
    )
    if (merged["_merge"] != "both").any():
        raise ValueError("Method A and Method B do not cover the exact same set of episodes.")

    a_vals = merged[f"{metric}_a"].to_numpy(dtype=np.float64)
    b_vals = merged[f"{metric}_b"].to_numpy(dtype=np.float64)
    diffs = a_vals - b_vals

    mean_diff, ci_low, ci_high = bootstrap_ci(
        diffs, stat_fn=np.mean, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
    )

    non_zero = diffs[np.abs(diffs) > 1e-12]
    if len(non_zero) > 0:
        wilcoxon_p = float(stats.wilcoxon(non_zero, alternative="two-sided").pvalue)
    else:
        wilcoxon_p = 1.0

    return {
        "n_episodes": int(len(diffs)),
        "mean_a": float(np.mean(a_vals)),
        "mean_b": float(np.mean(b_vals)),
        "mean_diff": mean_diff,
        "mean_diff_ci_low": ci_low,
        "mean_diff_ci_high": ci_high,
        "iqm_diff": interquartile_mean(diffs),
        "a_wins": int((diffs > 1e-12).sum()),
        "ties": int((np.abs(diffs) <= 1e-12).sum()),
        "b_wins": int((diffs < -1e-12).sum()),
        "wilcoxon_p_value": wilcoxon_p,
    }


def summarize_failures(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("method", "budget_level"),
    num_ticks: int = 48,
    low_utilization_threshold: float = 0.5,
) -> pd.DataFrame:
    """Quantify budget, pacing, and constraint failure modes per method/setting.

    Tracks hard budget violations, CPA constraint violations, under-spending
    episodes (``budget_utilization < low_utilization_threshold``), early budget
    exhaustion (``last_tick < num_ticks - 1``, when ``last_tick`` is present),
    and zero-conversion episodes.
    """
    validate_episode_results(df, group_cols=group_cols)

    def _agg(part: pd.DataFrame) -> dict[str, float | int]:
        row: dict[str, float | int] = {
            "episodes": int(len(part)),
            "hard_budget_violations": int(part["hard_budget_violation"].astype(bool).sum()),
            "under_utilization_rate": float((part["budget_utilization"] < low_utilization_threshold).mean()),
            "zero_conversion_rate": float((part["total_conversions"] <= 0).mean()),
        }
        if "cpa_violation" in part.columns:
            row["cpa_violation_rate"] = float(part["cpa_violation"].astype(bool).mean())
        if "last_tick" in part.columns:
            row["early_exhaustion_rate"] = float((part["last_tick"] < (num_ticks - 1)).mean())
            row["mean_last_tick"] = float(part["last_tick"].mean())
        return row

    if not group_cols:
        return pd.DataFrame([_agg(df)])

    rows = []
    for keys, part in df.groupby(list(group_cols), sort=True, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        summary = dict(zip(group_cols, key_tuple))
        summary.update(_agg(part))
        rows.append(summary)
    return pd.DataFrame(rows)
