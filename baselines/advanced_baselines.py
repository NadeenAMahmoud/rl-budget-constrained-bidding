"""AuctionEnv adapters for LP dual pacing and Disjoint LinUCB contextual bandit.

Both baselines follow Khaled's exact policy interface:
    policy(obs, info) -> np.ndarray shape (1,) in [-1, 1]

Fairness & anti-leakage rules:
- LP dual pacing calibrates shadow prices lambda* using TRAINING periods only.
  No validation or test clearing prices ever enter fit().
- LinUCB trains its disjoint linear reward models on TRAINING periods only
  using normalized one-step conversion reward (gamma = 0; no next-state value).
- Validation and test rollouts use frozen policies with zero adaptation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from baselines.phase1_policy_prototypes import LPDualPacing, LinUCBContextualBandit


def resolve_handoff_config(handoff_dir: str | Path) -> tuple[dict, str, str]:
    """Load Khaled's patched handoff run_config.json and fix relative processed_dir.

    Returns ``(config_dict, handoff_json_path, env_code_root)`` without mutating
    the files on disk.
    """
    base = Path(handoff_dir).resolve()
    full_dir = base / "outputs" / "full" if (base / "outputs" / "full").is_dir() else base
    run_config_path = full_dir / "run_config.json"
    handoff_path = full_dir / "khaled_handoff.json"
    if not run_config_path.exists():
        raise FileNotFoundError(f"Missing run_config.json at {run_config_path}")

    import json

    with open(run_config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Khaled's config stores processed_dir relative to rl-project/ ("outputs/full/data/processed").
    processed_dir = full_dir / "data" / "processed"
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Missing processed data dir at {processed_dir}")
    config["data"]["processed_dir"] = str(processed_dir)

    # Locate env code snapshot directory (either rl-project/ or repo root).
    env_root = full_dir.parents[1] if (full_dir.parents[1] / "environment" / "auction_env.py").exists() else base
    return config, str(handoff_path), str(env_root)


def load_auction_env_module(env_root: str | Path):
    """Import Khaled's exact patched environment.auction_env module."""
    env_root_str = str(Path(env_root).resolve())
    if env_root_str not in sys.path:
        sys.path.insert(0, env_root_str)
    import environment.auction_env as auction_env  # type: ignore

    return auction_env


def fit_lp_dual_stats(
    train_env,
    *,
    budget_scale: float | None = None,
    max_bid_coef: float | None = None,
    episode_indices: Sequence[int] | None = None,
    iterations: int = 80,
) -> dict[str, float]:
    """Fit per-campaign LP shadow-price multipliers on TRAINING episodes only.

    Uses ``v_j = pValue_j * cpa_target`` and clearing price ``p_j = price_j``
    (matching ``train_env.price_source``) under the scaled budget
    ``B = budget_scale * ep['budget']``.
    """
    indices = list(range(len(train_env.episodes))) if episode_indices is None else list(episode_indices)
    scale = float(train_env.budget_scale if budget_scale is None else budget_scale)
    cap_coef = float(train_env.max_bid_coef if max_bid_coef is None else max_bid_coef)

    alphas: list[float] = []
    lambdas: list[float] = []
    for idx in indices:
        ep = train_env.get_episode(int(idx))
        values = np.asarray(ep["pValue"], dtype=np.float64) * float(ep["cpa"])
        prices_raw = ep["price"] if train_env.price_source == "competitor" else ep["leastWinningCost"]
        prices = np.asarray(prices_raw, dtype=np.float64)
        budget = max(scale * float(ep["budget"]), 1e-8)

        lp = LPDualPacing().fit(values, prices, budget, iterations=iterations)
        alphas.append(lp.bid_multiplier(clip=(0.0, cap_coef)))
        lambdas.append(float(lp.fitted_lambda))

    alpha_arr = np.asarray(alphas, dtype=np.float64)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    finite_lam = lam_arr[np.isfinite(lam_arr)]
    return {
        "n_episodes": int(len(alpha_arr)),
        "alpha_median": float(np.median(alpha_arr)),
        "alpha_mean": float(np.mean(alpha_arr)),
        "alpha_q25": float(np.quantile(alpha_arr, 0.25)),
        "alpha_q75": float(np.quantile(alpha_arr, 0.75)),
        "alpha_q60": float(np.quantile(alpha_arr, 0.60)),
        "alpha_q40": float(np.quantile(alpha_arr, 0.40)),
        "lambda_median": float(np.median(finite_lam)) if len(finite_lam) else 1.0,
    }


def coef_to_action_fn(coef: float, max_bid_coef: float) -> float:
    action = 2.0 * float(coef) / float(max_bid_coef) - 1.0
    return float(np.clip(action, -1.0, 1.0))


def make_lp_pacing_policy(
    alpha_init: float,
    max_bid_coef: float,
    spend_schedule: Sequence[float] | None = None,
    *,
    mode: str = "dual_adaptive",
    eta: float = 1.0,
    lambda_min: float = 1e-4,
    lambda_max: float = 100.0,
    scale_mult: float = 1.0,
) -> Callable[[np.ndarray, dict], np.ndarray]:
    """Create a per-episode LP dual pacing policy compatible with AuctionEnv.

    Modes:
    - ``"static"``: fixed bid coefficient ``clip(alpha_init * scale_mult, 0, max_bid_coef)``
    - ``"dual_adaptive"``: online mirror-descent update on shadow price ``lambda_t``
      using own spend progress vs. training-period ``spend_schedule``:
          ``lambda <- clip(lambda * exp(eta * (actual_frac - target_frac)), lambda_min, lambda_max)``
          ``coef_t = clip(1 / lambda, 0, max_bid_coef)``
    """
    init_coef = float(np.clip(alpha_init * scale_mult, 1e-4, max_bid_coef))
    if mode == "static":
        action = np.array([coef_to_action_fn(init_coef, max_bid_coef)], dtype=np.float32)

        def static_policy(obs, info):
            return action

        return static_policy

    if mode != "dual_adaptive":
        raise ValueError(f"Unknown LP pacing mode: {mode!r}")
    if spend_schedule is None:
        raise ValueError("dual_adaptive LP pacing requires training spend_schedule.")

    schedule = np.asarray(spend_schedule, dtype=np.float64)
    state = {"log_lambda": float(np.log(np.clip(1.0 / init_coef, lambda_min, lambda_max)))}

    def adaptive_policy(obs, info):
        t = int(info["time_step"])
        budget = max(float(info["budget"]), 1e-8)
        if t > 0:
            idx = min(t, len(schedule) - 1)
            target_frac = float(schedule[idx])
            actual_frac = float(info["total_spend"]) / budget
            spend_error = actual_frac - target_frac
            # If overspending (error > 0), increase lambda to lower bid coef.
            state["log_lambda"] = float(
                np.clip(
                    state["log_lambda"] + float(eta) * spend_error,
                    np.log(lambda_min),
                    np.log(lambda_max),
                )
            )
        coef = float(np.clip(np.exp(-state["log_lambda"]), 0.0, max_bid_coef))
        return np.array([coef_to_action_fn(coef, max_bid_coef)], dtype=np.float32)

    return adaptive_policy


def _context_from_obs(obs: np.ndarray) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float64).reshape(-1)
    return np.concatenate(([1.0], x))


def train_linucb_bandit(
    train_env,
    actions: Sequence[float],
    *,
    alpha: float = 0.5,
    ridge: float = 1.0,
    n_passes: int = 1,
    seed: int = 0,
    use_expected_reward: bool = False,
    reward_mode: str = "raw",
    shaped_params: dict | None = None,
) -> LinUCBContextualBandit:
    """Train a frozen-ready disjoint LinUCB bandit on TRAINING episodes only.

    One-step contextual bandit update (gamma = 0; uses immediate reward only).
    Reward normalization matches ``online_rl/online_rl/rewards.py``:
    ``scale = max(reference_budget / max(cpa_target, 1e-8), 1e-8)``.
    """
    bandit = LinUCBContextualBandit(actions, alpha=alpha, ridge=ridge)
    max_bid_coef = float(train_env.max_bid_coef)
    rng = np.random.default_rng(seed)
    n_ep = len(train_env.episodes)
    sp = shaped_params or {"target_utilization": 0.8, "underspend_coef": 1.0, "cpa_coef": 1.0}

    for pass_idx in range(n_passes):
        order = rng.permutation(n_ep)
        for ep_pos, ep_idx in enumerate(order):
            ep_seed = int(seed * 100_000 + pass_idx * 10_000 + int(ep_idx))
            obs, info = train_env.reset(seed=ep_seed, options={"episode_index": int(ep_idx)})
            terminated = False
            truncated = False
            while not (terminated or truncated):
                ctx = _context_from_obs(obs)
                arm = bandit.select(ctx)
                coef = float(np.clip(bandit.action_value(arm), 0.0, max_bid_coef))
                act = np.array([coef_to_action_fn(coef, max_bid_coef)], dtype=np.float32)
                next_obs, _, terminated, truncated, info = train_env.step(act)

                step_conv = (
                    float(info["step_expected_conversions"])
                    if use_expected_reward
                    else float(info["step_conversions"])
                )
                cpa_target = max(float(info["cpa_target"]), 1e-8)
                scale = max(float(info["reference_budget"]) / cpa_target, 1e-8)
                r = step_conv
                if reward_mode == "shaped" and terminated:
                    util = float(info["total_spend"]) / max(float(info["budget"]), 1e-8)
                    shortfall = max(0.0, sp["target_utilization"] - util)
                    u_pen = shortfall * float(info["budget"]) / cpa_target
                    allowed = cpa_target * float(info["total_conversions"])
                    c_pen = max(0.0, float(info["total_spend"]) - allowed) / cpa_target
                    r -= sp["underspend_coef"] * u_pen + sp["cpa_coef"] * c_pen
                bandit.update(ctx, arm, r / scale)
                obs = next_obs
    return bandit


def make_frozen_linucb_policy(
    bandit: LinUCBContextualBandit,
    max_bid_coef: float,
) -> Callable[[np.ndarray, dict], np.ndarray]:
    """Return a deterministic greedy (alpha=0, no updates) policy from a trained bandit."""
    # Precompute arm ridge regressions once for fast, reproducible rollout evaluation.
    thetas = []
    for a in range(len(bandit.actions)):
        thetas.append(np.linalg.solve(bandit.A[a], bandit.b[a]))
    theta_mat = np.vstack(thetas)  # shape (n_arms, d)
    actions = np.asarray(bandit.actions, dtype=np.float64)

    def policy(obs, info):
        ctx = _context_from_obs(obs)
        scores = theta_mat @ ctx
        arm = int(np.argmax(scores))
        coef = float(np.clip(actions[arm], 0.0, max_bid_coef))
        return np.array([coef_to_action_fn(coef, max_bid_coef)], dtype=np.float32)

    return policy


def save_bandit_checkpoint(bandit: LinUCBContextualBandit, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        actions=bandit.actions,
        alpha=np.array([bandit.alpha]),
        ridge=np.array([bandit.ridge]),
        A=bandit.A,
        b=bandit.b,
    )
    return out


def load_bandit_checkpoint(path: str | Path) -> LinUCBContextualBandit:
    data = np.load(path)
    bandit = LinUCBContextualBandit(
        data["actions"],
        alpha=float(data["alpha"][0]),
        ridge=float(data["ridge"][0]),
    )
    bandit.A = np.array(data["A"], dtype=np.float64)
    bandit.b = np.array(data["b"], dtype=np.float64)
    return bandit


def summarize_val_df(df: pd.DataFrame) -> dict[str, float | int]:
    total_conv = float(df["total_conversions"].sum())
    total_spend = float(df["total_spend"].sum())
    return {
        "episodes": int(len(df)),
        "total_conversions": float(df["total_conversions"].mean()),
        "total_expected_conversions": float(df["total_expected_conversions"].mean()),
        "total_spend": float(df["total_spend"].mean()),
        "budget_utilization": float(df["budget_utilization"].mean()),
        "aggregate_cpa": (total_spend / total_conv) if total_conv > 0 else float("nan"),
        "cpa_violation_rate": float(df["cpa_violation"].astype(bool).mean()),
        "score": float(df["score"].mean()),
        "hard_budget_violations": int(df["hard_budget_violation"].astype(bool).sum()),
    }
