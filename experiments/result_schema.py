"""Shared episode-result schema, revised-matrix constants, and safe derived-metric helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = {
    "fixed",
    "value_proportional",
    "pid",
    "lp_pacing",
    "contextual_bandit",
    "online_rl",
    "offline_rl",
}
NON_RL_METHODS = {"fixed", "value_proportional", "pid", "lp_pacing", "contextual_bandit"}
RL_METHODS = {"online_rl", "offline_rl"}

BUDGET_LEVELS = ("low", "medium", "high")
REWARD_TYPES = ("raw", "shaped", "not_applicable")
STATE_VARIANTS = ("full", "no_budget", "not_applicable")

REVISED_MAIN_SEEDS = (0, 1, 2)
REVISED_STATE_ABLATION_BUDGET = "medium"
REVISED_STATE_ABLATION_REWARD = "shaped"
REVISED_STATE_ABLATION_SEEDS = (0, 1, 2)
REMOVED_BUDGET_FEATURES = ("budget_left_ratio", "remaining_budget_ref", "last_spend_ref")
REVISED_EXPECTED_ENV_VERSION = "2026-12-18"
REVISED_EXPECTED_DATA_FINGERPRINT = "9af738468a61994e"

KHALED_SUMMARY_KEYS = (
    "period",
    "advertiser",
    "episode_index",
    "budget",
    "reference_budget",
    "cpa_target",
    "total_spend",
    "total_conversions",
    "total_expected_conversions",
    "total_wins",
    "budget_utilization",
    "cpa",
    "cpa_violation",
    "overspend",
    "hard_budget_violation",
    "score",
    "dropped_wins",
    "time_step",
    "episode_reward",
    "last_tick",
)

REQUIRED_COLUMNS = (
    "method",
    "run_id",
    "split",
    "budget_level",
    "reward_type",
    "seed",
    "period",
    "advertiser",
    "budget",
    "total_spend",
    "total_conversions",
    "budget_utilization",
    "hard_budget_violation",
)
NUMERIC_COLUMNS = (
    "seed",
    "period",
    "budget",
    "total_spend",
    "total_conversions",
    "budget_utilization",
    "hard_budget_violation",
)


def normalize_episode_results(
    df: pd.DataFrame,
    *,
    method: str,
    run_id: str,
    split: str,
    budget_level: str,
    reward_type: str = "not_applicable",
    seed: int = 0,
    state_variant: str = "not_applicable",
    env_version: str | None = None,
    data_fingerprint: str | None = None,
    run_config_fingerprint: str | None = None,
) -> pd.DataFrame:
    """Attach canonical shared metadata columns to an AuctionEnv episode summary table."""
    out = df.copy()
    out["method"] = method
    out["run_id"] = run_id
    out["split"] = split
    out["budget_level"] = budget_level
    out["reward_type"] = reward_type
    out["seed"] = int(seed)
    out["state_variant"] = state_variant
    if env_version is not None:
        out["env_version"] = env_version
    if data_fingerprint is not None:
        out["data_fingerprint"] = data_fingerprint
    if run_config_fingerprint is not None:
        out["run_config_fingerprint"] = run_config_fingerprint
    return out


def validate_results(df: pd.DataFrame, *, require_conversion_value: bool = False) -> dict:
    """Validate an integrated episode-level results DataFrame."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if require_conversion_value and "total_conversion_value" not in df.columns:
        missing.append("total_conversion_value")
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Results table is empty")
    if not set(df.method.dropna().unique()).issubset(METHODS):
        raise ValueError(f"Unknown method(s): {sorted(set(df.method.dropna().unique()) - METHODS)}")
    if not set(df.split.dropna().unique()).issubset({"val", "test"}):
        raise ValueError("split must contain only 'val' or 'test'")
    if not set(df.budget_level.dropna().unique()).issubset(set(BUDGET_LEVELS)):
        raise ValueError("budget_level must contain low, medium, or high")
    if "reward_type" in df and not set(df.reward_type.dropna().unique()).issubset(set(REWARD_TYPES)):
        raise ValueError(f"Unknown reward_type(s): {sorted(set(df.reward_type.dropna().unique()) - set(REWARD_TYPES))}")
    if "state_variant" in df and not set(df.state_variant.dropna().unique()).issubset(set(STATE_VARIANTS)):
        raise ValueError(
            f"Unknown state_variant(s): {sorted(set(df.state_variant.dropna().unique()) - set(STATE_VARIANTS))}"
        )
    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{col} contains missing or non-finite values")
    for col in ("budget", "total_spend", "total_conversions"):
        if (pd.to_numeric(df[col]) < 0).any():
            raise ValueError(f"{col} cannot be negative")
    if (pd.to_numeric(df.budget) <= 0).any():
        raise ValueError("budget must be positive")
    keys = ["method", "run_id", "period", "advertiser"]
    if df.duplicated(keys).any():
        raise ValueError(f"Duplicate episode keys: {keys}")
    if "total_conversion_value" in df:
        v = pd.to_numeric(df.total_conversion_value, errors="coerce")
        if (v.dropna() < 0).any():
            raise ValueError("total_conversion_value cannot be negative")
    hard_violations = int(df["hard_budget_violation"].astype(bool).sum())
    return {
        "rows": int(len(df)),
        "methods": sorted(df.method.unique().tolist()),
        "splits": sorted(df.split.unique().tolist()),
        "hard_budget_violations": hard_violations,
        "conversion_value_available": bool(
            "total_conversion_value" in df and df.total_conversion_value.notna().any()
        ),
    }


def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with CPA and genuine-value ROAS; unavailable values stay NaN."""
    out = df.copy()
    spend = pd.to_numeric(out.total_spend, errors="coerce")
    conversions = pd.to_numeric(out.total_conversions, errors="coerce")
    out["cpa"] = np.where(conversions > 0, spend / conversions, np.nan)
    value_col = "total_conversion_value" if "total_conversion_value" in out else (
        "conversion_value" if "conversion_value" in out else None
    )
    if value_col is not None:
        value = pd.to_numeric(out[value_col], errors="coerce")
        out["roas"] = np.where((spend > 0) & value.notna(), value / spend, np.nan)
    else:
        out["roas"] = np.nan
    return out


def aggregate_roas(df: pd.DataFrame) -> float:
    """Aggregate ROAS = sum(actual conversion value) / sum(spend)."""
    value_col = "total_conversion_value" if "total_conversion_value" in df else (
        "conversion_value" if "conversion_value" in df else None
    )
    if value_col is None:
        return float("nan")
    value = pd.to_numeric(df[value_col], errors="coerce")
    spend = pd.to_numeric(df.total_spend, errors="coerce")
    valid = value.notna() & spend.notna()
    denominator = float(spend[valid].sum())
    return float(value[valid].sum() / denominator) if denominator > 0 else float("nan")
