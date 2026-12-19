"""Run validation-only tuning for LP pacing and LinUCB + unified 5-method validation report.

STRICT ANTI-LEAKAGE:
- Never loads or evaluates the held-out test split (periods 16-19).
- LP dual shadow prices are fitted strictly on training periods (7-12).
- LinUCB policies are trained strictly on training periods (7-12) and frozen
  for validation rollouts.
- All 5 non-RL methods are evaluated on the exact same 96 validation episodes
  (eval_seed = 1000, hard budget mode, env_version = 2026-12-18, max_bid_coef = 12.5).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.advanced_baselines import (
    fit_lp_dual_stats,
    load_auction_env_module,
    make_frozen_linucb_policy,
    make_lp_pacing_policy,
    resolve_handoff_config,
    save_bandit_checkpoint,
    summarize_val_df,
    train_linucb_bandit,
)
from evaluation.evaluation import (
    compare_methods_paired,
    summarize_episodes,
    summarize_failures,
)
from evaluation.plots import (
    plot_cpa_vs_conversions,
    plot_metric_by_budget,
    plot_tuning_curves,
    plot_utilization_and_violations,
)
from evaluation.test_gate import evaluate_test_gate
from experiments.result_schema import (
    BUDGET_LEVELS,
    NON_RL_METHODS,
    normalize_episode_results,
    validate_results,
)


def _lp_candidates(stats: dict[str, float]) -> list[dict]:
    """Exactly 20 LP pacing candidates (matching Khaled's n_trials = 20 budget)."""
    base = stats["alpha_median"]
    candidates = [
        # 5 static dual-calibrated variants
        {"mode": "static", "anchor": "alpha_q25", "alpha_init": stats["alpha_q25"], "eta": 0.0, "scale_mult": 1.0},
        {"mode": "static", "anchor": "alpha_q40", "alpha_init": stats["alpha_q40"], "eta": 0.0, "scale_mult": 1.0},
        {"mode": "static", "anchor": "alpha_median", "alpha_init": base, "eta": 0.0, "scale_mult": 1.0},
        {"mode": "static", "anchor": "alpha_q60", "alpha_init": stats["alpha_q60"], "eta": 0.0, "scale_mult": 1.0},
        {"mode": "static", "anchor": "alpha_q75", "alpha_init": stats["alpha_q75"], "eta": 0.0, "scale_mult": 1.0},
    ]
    # 15 online primal-dual mirror-descent pacing variants (3 anchors x 5 step sizes)
    for anchor, mult in (("alpha_median", 0.75), ("alpha_median", 1.0), ("alpha_median", 1.25)):
        for eta in (0.5, 1.0, 2.0, 4.0, 8.0):
            candidates.append(
                {
                    "mode": "dual_adaptive",
                    "anchor": f"{anchor}*{mult}",
                    "alpha_init": base,
                    "eta": eta,
                    "scale_mult": mult,
                }
            )
    assert len(candidates) == 20
    return candidates


def _linucb_candidates() -> list[dict]:
    """12 well-spaced disjoint LinUCB candidates (within n_trials <= 20 budget)."""
    grid_narrow = [0.5, 0.9, 1.25, 1.6, 2.0, 2.5, 3.2]
    grid_wide = [0.5, 1.0, 1.5, 2.0, 2.75, 3.75, 5.0, 7.0]
    candidates = []
    for grid_name, grid in (("narrow7", grid_narrow), ("wide8", grid_wide)):
        for alpha in (0.25, 1.0):
            for ridge in (1.0, 10.0):
                candidates.append(
                    {
                        "grid_name": grid_name,
                        "actions": grid,
                        "alpha": alpha,
                        "ridge": ridge,
                        "n_passes": 1,
                        "reward_mode": "raw",
                    }
                )
    # Add 4 shaped-reward variants using the 7-arm narrow grid for comparison
    for alpha in (0.25, 1.0):
        for ridge in (1.0, 10.0):
            candidates.append(
                {
                    "grid_name": "narrow7",
                    "actions": grid_narrow,
                    "alpha": alpha,
                    "ridge": ridge,
                    "n_passes": 1,
                    "reward_mode": "shaped",
                }
            )
    assert len(candidates) == 12
    return candidates


def main() -> None:
    t_start = time.time()
    handoff_dir = REPO_ROOT / "results" / "rl-project"
    out_dir = REPO_ROOT / "results" / "advanced_baselines"
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config, handoff_path, env_root = resolve_handoff_config(handoff_dir)
    handoff = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    print(f"Loaded handoff: env_version={handoff['env_version']} data_fp={handoff['data_fingerprint']}")
    print(f"max_bid_coef={config['env']['max_bid_coef']} price_source={config['env']['price_source']}")

    auction_env = load_auction_env_module(env_root)
    import importlib.util

    cb_path = Path(env_root) / "baselines" / "classical_baselines.py"
    spec = importlib.util.spec_from_file_location("khaled_classical_baselines", cb_path)
    assert spec is not None and spec.loader is not None
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)

    prep = auction_env.load_preprocessing_config(config)
    spend_schedule = prep["spend_schedule"]
    max_bid_coef = float(config["env"]["max_bid_coef"])
    eval_seed = int(config["env"]["eval_seed"])

    classical_sel_path = handoff_dir / "outputs" / "full" / "results" / "baselines" / "selection.json"
    classical_sel = json.loads(classical_sel_path.read_text(encoding="utf-8"))["selected"]

    lp_tuning_rows: list[dict] = []
    linucb_tuning_rows: list[dict] = []
    all_val_episodes: list[pd.DataFrame] = []
    selected: dict[str, dict] = {"lp_pacing": {}, "contextual_bandit": {}}
    lp_calibration: dict[str, dict] = {}

    for budget_level in BUDGET_LEVELS:
        print(f"\n=== Budget level: {budget_level} ({config['env']['budget_levels'][budget_level]}x) ===")
        train_env = auction_env.make_env(config, "train", budget_level=budget_level, budget_mode="hard")
        val_env = auction_env.make_env(config, "val", budget_level=budget_level, budget_mode="hard")
        val_flat_env = auction_env.make_env(
            config, "val", budget_level=budget_level, budget_mode="hard", bid_type="flat"
        )
        val_indices = auction_env.eval_episode_indices(config, "val", len(val_env.episodes))
        print(f"train_episodes={len(train_env.episodes)} | val_episodes_subset={len(val_indices)}")

        # 1. Re-evaluate Khaled's frozen classical baselines on exact same val subset for unified CSVs
        for method_name in ("fixed", "value_proportional", "pid"):
            params = classical_sel[method_name][budget_level]
            if method_name == "fixed":
                env_use = val_flat_env
                make_pol = lambda p=params: cb.make_constant_policy(p["coef"], max_bid_coef)
            elif method_name == "value_proportional":
                env_use = val_env
                make_pol = lambda p=params: cb.make_constant_policy(p["coef"], max_bid_coef)
            else:
                env_use = val_env
                make_pol = lambda p=params: cb.make_pid_policy(
                    p["base_coef"], p["kp"], p["ki"], p["kd"], spend_schedule, max_bid_coef,
                    integral_limit=config["baselines"]["pid_integral_limit"],
                )
            df = auction_env.evaluate_policy_episodes(env_use, make_pol, val_indices, base_seed=eval_seed)
            df = normalize_episode_results(
                df,
                method=method_name,
                run_id=f"{method_name}_{budget_level}_val",
                split="val",
                budget_level=budget_level,
                reward_type="not_applicable",
                seed=0,
                state_variant="not_applicable",
                env_version=handoff["env_version"],
                data_fingerprint=handoff["data_fingerprint"],
                run_config_fingerprint=handoff["run_config_fingerprint"],
            )
            all_val_episodes.append(df)
            s = summarize_val_df(df)
            print(
                f"  [{method_name:18s}] conv={s['total_conversions']:.3f} "
                f"util={s['budget_utilization']:.3f} cpa={s['aggregate_cpa']:.2f} "
                f"hard_viol={s['hard_budget_violations']}"
            )

        # 2. LP Pacing: calibrate on training periods ONLY (7-12), tune on val (13-15)
        t0 = time.time()
        lp_stats = fit_lp_dual_stats(train_env)
        lp_calibration[budget_level] = lp_stats
        print(
            f"  LP train calibration ({time.time() - t0:.1f}s): "
            f"alpha_q25={lp_stats['alpha_q25']:.3f} med={lp_stats['alpha_median']:.3f} "
            f"q75={lp_stats['alpha_q75']:.3f} mean={lp_stats['alpha_mean']:.3f}"
        )
        best_lp = None
        best_lp_df = None
        for trial, cand in enumerate(_lp_candidates(lp_stats)):
            make_pol = lambda c=cand: make_lp_pacing_policy(
                c["alpha_init"],
                max_bid_coef,
                spend_schedule=spend_schedule,
                mode=c["mode"],
                eta=c["eta"],
                scale_mult=c["scale_mult"],
            )
            df = auction_env.evaluate_policy_episodes(val_env, make_pol, val_indices, base_seed=eval_seed)
            s = summarize_val_df(df)
            row = {
                "budget_level": budget_level,
                "trial": trial,
                "mode": cand["mode"],
                "anchor": cand["anchor"],
                "alpha_init": cand["alpha_init"],
                "eta": cand["eta"],
                "scale_mult": cand["scale_mult"],
                **s,
            }
            lp_tuning_rows.append(row)
            if best_lp is None or s["total_conversions"] > best_lp["total_conversions"]:
                best_lp = row
                best_lp_df = df

        assert best_lp is not None and best_lp_df is not None
        selected["lp_pacing"][budget_level] = {
            k: best_lp[k] for k in ("mode", "anchor", "alpha_init", "eta", "scale_mult", "total_conversions", "aggregate_cpa", "budget_utilization", "cpa_violation_rate", "score")
        }
        best_lp_df = normalize_episode_results(
            best_lp_df,
            method="lp_pacing",
            run_id=f"lp_pacing_{budget_level}_val",
            split="val",
            budget_level=budget_level,
            reward_type="not_applicable",
            seed=0,
            state_variant="not_applicable",
            env_version=handoff["env_version"],
            data_fingerprint=handoff["data_fingerprint"],
            run_config_fingerprint=handoff["run_config_fingerprint"],
        )
        all_val_episodes.append(best_lp_df)
        print(
            f"  [lp_pacing BEST    ] mode={best_lp['mode']} anchor={best_lp['anchor']} eta={best_lp['eta']} "
            f"conv={best_lp['total_conversions']:.3f} util={best_lp['budget_utilization']:.3f} "
            f"cpa={best_lp['aggregate_cpa']:.2f} hard_viol={best_lp['hard_budget_violations']}"
        )

        # 3. LinUCB Contextual Bandit: train on training periods ONLY (7-12), tune frozen greedy on val (13-15)
        best_cb = None
        best_cb_df = None
        best_bandit = None
        for trial, cand in enumerate(_linucb_candidates()):
            t1 = time.time()
            bandit = train_linucb_bandit(
                train_env,
                cand["actions"],
                alpha=cand["alpha"],
                ridge=cand["ridge"],
                n_passes=cand["n_passes"],
                seed=0,
                reward_mode=cand["reward_mode"],
            )
            train_s = time.time() - t1
            make_pol = lambda b=bandit: make_frozen_linucb_policy(b, max_bid_coef)
            df = auction_env.evaluate_policy_episodes(val_env, make_pol, val_indices, base_seed=eval_seed)
            s = summarize_val_df(df)
            row = {
                "budget_level": budget_level,
                "trial": trial,
                "grid_name": cand["grid_name"],
                "actions": json.dumps(cand["actions"]),
                "alpha": cand["alpha"],
                "ridge": cand["ridge"],
                "n_passes": cand["n_passes"],
                "reward_mode": cand["reward_mode"],
                "train_seconds": round(train_s, 2),
                **s,
            }
            linucb_tuning_rows.append(row)
            if best_cb is None or s["total_conversions"] > best_cb["total_conversions"]:
                best_cb = row
                best_cb_df = df
                best_bandit = bandit

        assert best_cb is not None and best_cb_df is not None and best_bandit is not None
        ckpt_path = save_bandit_checkpoint(best_bandit, ckpt_dir / f"linucb_{budget_level}_seed0.npz")
        selected["contextual_bandit"][budget_level] = {
            k: best_cb[k]
            for k in ("grid_name", "actions", "alpha", "ridge", "n_passes", "reward_mode", "total_conversions", "aggregate_cpa", "budget_utilization", "cpa_violation_rate", "score")
        }
        selected["contextual_bandit"][budget_level]["checkpoint"] = str(ckpt_path.relative_to(REPO_ROOT))
        best_cb_df = normalize_episode_results(
            best_cb_df,
            method="contextual_bandit",
            run_id=f"contextual_bandit_{budget_level}_val",
            split="val",
            budget_level=budget_level,
            reward_type=best_cb["reward_mode"],
            seed=0,
            state_variant="full",
            env_version=handoff["env_version"],
            data_fingerprint=handoff["data_fingerprint"],
            run_config_fingerprint=handoff["run_config_fingerprint"],
        )
        all_val_episodes.append(best_cb_df)
        print(
            f"  [linucb BEST       ] grid={best_cb['grid_name']} reward={best_cb['reward_mode']} "
            f"alpha={best_cb['alpha']} ridge={best_cb['ridge']} "
            f"conv={best_cb['total_conversions']:.3f} util={best_cb['budget_utilization']:.3f} "
            f"cpa={best_cb['aggregate_cpa']:.2f} hard_viol={best_cb['hard_budget_violations']}"
        )

        train_env.close()
        val_env.close()
        val_flat_env.close()

    # Save tuning tables and frozen validation selections
    lp_tuning_df = pd.DataFrame(lp_tuning_rows)
    linucb_tuning_df = pd.DataFrame(linucb_tuning_rows)
    lp_tuning_df.to_csv(out_dir / "lp_tuning_validation.csv", index=False)
    linucb_tuning_df.to_csv(out_dir / "linucb_tuning_validation.csv", index=False)

    episodes_df = pd.concat(all_val_episodes, ignore_index=True)
    validation_check = validate_results(episodes_df)
    print(f"\nSchema validation passed: {validation_check}")
    assert validation_check["hard_budget_violations"] == 0, "Hard budget violation detected!"
    episodes_df.to_csv(out_dir / "non_rl_val_episodes.csv", index=False)

    summary_df = summarize_episodes(
        episodes_df,
        group_cols=("method", "budget_level"),
        primary_metric="total_conversions",
        n_resamples=5000,
        seed=42,
    )
    summary_df.to_csv(out_dir / "non_rl_val_summary.csv", index=False)

    failures_df = summarize_failures(episodes_df, group_cols=("method", "budget_level"))
    failures_df.to_csv(out_dir / "non_rl_val_failures.csv", index=False)

    # Paired comparisons vs PID on validation episodes
    paired_rows = []
    for budget_level in BUDGET_LEVELS:
        pid_df = episodes_df[(episodes_df["method"] == "pid") & (episodes_df["budget_level"] == budget_level)]
        for other in ("lp_pacing", "contextual_bandit", "value_proportional", "fixed"):
            oth_df = episodes_df[(episodes_df["method"] == other) & (episodes_df["budget_level"] == budget_level)]
            cmp_res = compare_methods_paired(oth_df, pid_df, metric="total_conversions", n_resamples=5000, seed=42)
            paired_rows.append({"budget_level": budget_level, "method": other, "baseline": "pid", **cmp_res})
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "non_rl_val_paired_vs_pid.csv", index=False)

    selection_payload = {
        "env_version": handoff["env_version"],
        "data_fingerprint": handoff["data_fingerprint"],
        "prep_fingerprint": handoff["prep_fingerprint"],
        "run_config_fingerprint": handoff["run_config_fingerprint"],
        "max_bid_coef": max_bid_coef,
        "split_used": "val_only (periods 13-15, 96 episodes; test periods 16-19 UNTOUCHED)",
        "eval_seed": eval_seed,
        "lp_train_calibration": lp_calibration,
        "selected": selected,
        "created_elapsed_sec": round(time.time() - t_start, 2),
    }
    (out_dir / "advanced_baselines_selection.json").write_text(
        json.dumps(selection_payload, indent=2), encoding="utf-8"
    )

    # Generate validation figures
    plot_metric_by_budget(
        summary_df,
        metric_prefix="total_conversions",
        stat="iqm",
        ylabel="Validation Conversions (IQM)",
        title="5 Non-RL Methods — Validation Conversions (IQM ± 95% Bootstrap CI)",
        output_path=fig_dir / "val_conversions_iqm.png",
    )
    plot_cpa_vs_conversions(
        summary_df,
        title="5 Non-RL Methods — Validation CPA vs. Mean Conversions",
        output_path=fig_dir / "val_cpa_vs_conversions.png",
    )
    plot_utilization_and_violations(
        summary_df,
        title="5 Non-RL Methods — Validation Utilization & CPA Violations",
        output_path=fig_dir / "val_utilization_violations.png",
    )
    lp_adapt = lp_tuning_df[lp_tuning_df["mode"] == "dual_adaptive"]
    if not lp_adapt.empty:
        lp_eta_best = lp_adapt.groupby(["budget_level", "eta"], as_index=False)["total_conversions"].max()
        plot_tuning_curves(
            lp_eta_best,
            method="lp_pacing",
            x_col="eta",
            y_col="total_conversions",
            title="LP Dual-Adaptive Pacing — Validation Conversions vs. Step Size η",
            output_path=fig_dir / "lp_tuning_eta.png",
        )

    # Run revised-matrix held-out test gate check (expected: BLOCKED until RL runs + mentor approval)
    gate_report = evaluate_test_gate(
        completed_rl_runs=[],
        frozen_non_rl_methods=sorted(NON_RL_METHODS),
        env_version=handoff["env_version"],
        data_fingerprint=handoff["data_fingerprint"],
        mentor_confirmed_three_seeds=False,
    )
    (out_dir / "test_gate_status.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    print(f"\nDone in {time.time() - t_start:.1f}s!")
    print(f"Outputs written to: {out_dir}")
    print(f"Test gate open: {gate_report['gate_open']} | Blockers: {gate_report['blockers']}")


if __name__ == "__main__":
    main()
