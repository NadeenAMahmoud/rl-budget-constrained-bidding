"""Revised-matrix held-out test gate for the 7-method AuctionNet study.

Checks whether every prerequisite for opening the held-out test split (periods
16-19) is satisfied under the revised December 2026 scope:
- Patched environment version (2026-12-18) and matching data fingerprint
- All 5 non-RL baselines frozen on validation (fixed, value_proportional, pid,
  lp_pacing, contextual_bandit)
- Both RL methods (online_rl, offline_rl) have 18 main runs (3 budgets x 2
  rewards x 3 seeds [0, 1, 2], state_variant='full') + 3 state-ablation runs
  (medium / shaped / seeds [0, 1, 2], state_variant='no_budget') = 21 runs each
- Zero soft-budget runs required
- Zero hard-budget violations in verified run records
- Explicit mentor confirmation flag for reducing seeds from 5 to 3
"""

from __future__ import annotations

from typing import Iterable, Mapping

from experiments.result_schema import (
    BUDGET_LEVELS,
    NON_RL_METHODS,
    REVISED_EXPECTED_DATA_FINGERPRINT,
    REVISED_EXPECTED_ENV_VERSION,
    REVISED_MAIN_SEEDS,
    REVISED_STATE_ABLATION_BUDGET,
    REVISED_STATE_ABLATION_REWARD,
    REVISED_STATE_ABLATION_SEEDS,
    RL_METHODS,
)


def expected_rl_run_specs(method: str) -> list[tuple[str, str, str, str, int]]:
    """Return the exact 21 required (method, budget, reward, state_variant, seed) tuples."""
    if method not in RL_METHODS:
        raise ValueError(f"Expected an RL method in {sorted(RL_METHODS)}, got '{method}'.")
    specs: list[tuple[str, str, str, str, int]] = []
    for budget in BUDGET_LEVELS:
        for reward in ("raw", "shaped"):
            for seed in REVISED_MAIN_SEEDS:
                specs.append((method, budget, reward, "full", seed))
    for seed in REVISED_STATE_ABLATION_SEEDS:
        specs.append(
            (method, REVISED_STATE_ABLATION_BUDGET, REVISED_STATE_ABLATION_REWARD, "no_budget", seed)
        )
    return specs


def evaluate_test_gate(
    completed_rl_runs: Iterable[Mapping[str, object]],
    frozen_non_rl_methods: Iterable[str],
    *,
    env_version: str | None = None,
    data_fingerprint: str | None = None,
    mentor_confirmed_three_seeds: bool = False,
    expected_env_version: str = REVISED_EXPECTED_ENV_VERSION,
    expected_data_fingerprint: str = REVISED_EXPECTED_DATA_FINGERPRINT,
) -> dict[str, object]:
    """Check whether the revised-scope held-out test gate is open.

    Each element in ``completed_rl_runs`` must be a dict-like record containing:
    ``method``, ``budget_level``, ``reward_type``, ``state_variant``, ``seed``,
    ``status`` (must be ``'finished'`` / ``'done'`` / ``'completed'``), and
    optionally ``hard_budget_violations`` (must be 0 if present).
    """
    blockers: list[str] = []

    if env_version != expected_env_version:
        blockers.append(
            f"env_version mismatch: got {env_version!r}, expected {expected_env_version!r}"
        )
    if data_fingerprint != expected_data_fingerprint:
        blockers.append(
            f"data_fingerprint mismatch: got {data_fingerprint!r}, expected {expected_data_fingerprint!r}"
        )
    if not mentor_confirmed_three_seeds:
        blockers.append("Mentor confirmation for 3-seed revised scope (0, 1, 2) is not recorded.")

    frozen_set = set(frozen_non_rl_methods)
    missing_non_rl = sorted(NON_RL_METHODS - frozen_set)
    if missing_non_rl:
        blockers.append(f"Missing frozen non-RL baseline selections: {missing_non_rl}")

    valid_done_statuses = {"finished", "done", "completed", "complete"}
    seen_specs: set[tuple[str, str, str, str, int]] = set()
    hard_violation_runs: list[str] = []
    for rec in completed_rl_runs:
        status = str(rec.get("status", "")).strip().lower()
        if status not in valid_done_statuses:
            continue
        method = str(rec.get("method", ""))
        budget = str(rec.get("budget_level", ""))
        reward = str(rec.get("reward_type", ""))
        state_variant = str(rec.get("state_variant", "full"))
        if state_variant == "no_budget_features":
            state_variant = "no_budget"
        seed = int(rec["seed"])
        spec = (method, budget, reward, state_variant, seed)
        seen_specs.add(spec)
        if int(rec.get("hard_budget_violations", 0) or 0) > 0:
            hard_violation_runs.append(str(rec.get("run_id", spec)))

    if hard_violation_runs:
        blockers.append(f"Hard budget violations found in runs: {hard_violation_runs}")

    missing_rl: dict[str, list[tuple[str, str, str, str, int]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for method in sorted(RL_METHODS):
        expected = expected_rl_run_specs(method)
        missing = [s for s in expected if s not in seen_specs]
        missing_rl[method] = missing
        counts[method] = {"expected": len(expected), "completed": len(expected) - len(missing)}
        if missing:
            blockers.append(
                f"{method}: {len(expected) - len(missing)}/{len(expected)} revised-scope runs ready "
                f"({len(missing)} missing)"
            )

    return {
        "gate_open": len(blockers) == 0,
        "scope": "revised_21_runs_per_rl_method",
        "mentor_confirmed_three_seeds": bool(mentor_confirmed_three_seeds),
        "non_rl_ready": sorted(frozen_set & NON_RL_METHODS),
        "non_rl_missing": missing_non_rl,
        "rl_counts": counts,
        "missing_rl_specs": missing_rl,
        "blockers": blockers,
    }
