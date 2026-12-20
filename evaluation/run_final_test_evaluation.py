"""Final held-out test evaluation and 7-method integration (revised scope).

Order of operations (strict):
1. Build the revised-scope test gate from the ACTUAL delivered run records
   (Nadeen: 21 SAC runs, Yasmin: 21 CQL runs) and abort unless gate_open.
2. Evaluate the 5 frozen non-RL baselines once on the held-out test split
   (periods 16-19, all 192 campaigns, eval_seed = 1000, hard budget).
3. Evaluate Yasmin's 21 frozen CQL checkpoints once on the same test episodes
   (same per-episode seeds 1000 + episode_index -> common random numbers).
4. Merge with Nadeen's delivered SAC test episodes (same seeds / episodes).
5. Statistics: episode-level summaries, seed-level RL aggregation, paired
   campaign-level comparisons (RL averaged over its 3 seeds per campaign),
   failure analysis, and the medium/shaped state ablation kept SEPARATE from
   the full-state main results.

No hyperparameter, reward variant, or checkpoint is selected using test data.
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

from baselines.advanced_baselines import (  # noqa: E402
    load_auction_env_module,
    load_bandit_checkpoint,
    make_frozen_linucb_policy,
    make_lp_pacing_policy,
    resolve_handoff_config,
)
from evaluation.evaluation import (  # noqa: E402
    aggregate_seed_runs,
    bootstrap_ci,
    compare_methods_paired,
    interquartile_mean,
    summarize_episodes,
    summarize_failures,
)
from evaluation.plots import (  # noqa: E402
    plot_cpa_vs_conversions,
    plot_metric_by_budget,
    plot_state_ablation,
    plot_utilization_and_violations,
)
from evaluation.test_gate import evaluate_test_gate  # noqa: E402
from experiments.result_schema import (  # noqa: E402
    BUDGET_LEVELS,
    NON_RL_METHODS,
    normalize_episode_results,
    validate_results,
)

TEAM = REPO_ROOT / "results" / "team_inputs"
OUT = REPO_ROOT / "results" / "final_test"
FIG = OUT / "figures"
KEEP_COLS = [
    "method", "run_id", "split", "budget_level", "reward_type", "seed", "state_variant",
    "period", "advertiser", "episode_index", "budget", "reference_budget", "cpa_target",
    "total_spend", "total_conversions", "total_expected_conversions", "total_wins",
    "budget_utilization", "cpa", "cpa_violation", "overspend", "hard_budget_violation",
    "score", "dropped_wins", "last_tick",
]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- gate inputs
def build_rl_run_records() -> list[dict]:
    recs: list[dict] = []
    on_main = pd.read_csv(TEAM / "online_rl" / "evaluation__test_main_per_seed.csv")
    on_abl = pd.read_csv(TEAM / "online_rl" / "evaluation__test_state_ablation_per_seed.csv")
    for df, variant in ((on_main, "full"), (on_abl, "no_budget")):
        for _, r in df.iterrows():
            recs.append({
                "run_id": f"online_rl_{r['name']}", "method": "online_rl",
                "budget_level": r["budget_level"], "reward_type": r["reward"],
                "state_variant": variant, "seed": int(r["seed"]),
                "status": "finished" if int(r["episodes"]) == 192 else "incomplete",
                "hard_budget_violations": int(r["hard_budget_violations"]),
            })
    status = pd.read_csv(TEAM / "offline_rl" / "code" / "results__offline__run_status.csv")
    status = status.drop_duplicates(subset=["run_id"], keep="last").reset_index(drop=True)
    for _, r in status.iterrows():
        rec_path = TEAM / "offline_rl" / "runs" / r["run_id"] / "record.json"
        model_path = TEAM / "offline_rl" / "runs" / r["run_id"] / "final_model.d3"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        ok = r["status"] == "done" and rec.get("status") == "done" and model_path.stat().st_size > 1000
        recs.append({
            "run_id": f"offline_rl_{r['run_id']}", "method": "offline_rl",
            "budget_level": r["budget"], "reward_type": r["reward_variant"],
            "state_variant": "no_budget" if "no_budget" in r["state_variant"] else "full",
            "seed": int(r["seed"]), "status": "finished" if ok else "incomplete",
            "hard_budget_violations": int(rec.get("val", {}).get("hard_budget_violations", 0)),
        })
    return recs


# ---------------------------------------------------------------- CQL loading
def load_cql(model_path: Path, hp: dict, obs_dim: int):
    import d3rlpy
    from d3rlpy.algos import CQLConfig

    algo = CQLConfig(
        batch_size=hp["batch_size"], gamma=hp["gamma"],
        actor_learning_rate=hp["actor_learning_rate"],
        critic_learning_rate=hp["critic_learning_rate"],
        conservative_weight=hp["conservative_weight"],
        n_action_samples=hp["n_action_samples"], n_critics=hp["n_critics"], tau=hp["tau"],
    ).create(device="cpu:0")
    algo.create_impl((obs_dim,), 1)
    algo.load_model(str(model_path))
    return algo


def make_cql_policy(algo):
    def policy(obs, info):
        act = algo.predict(np.asarray(obs, dtype=np.float32).reshape(1, -1))[0]
        return np.clip(np.asarray(act, dtype=np.float32).reshape(1), -1.0, 1.0)
    return policy


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    config, handoff_path, env_root = resolve_handoff_config(REPO_ROOT / "results" / "rl-project")
    handoff = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
    nadeen_cfg = json.loads((TEAM / "online_rl" / "config_used.json").read_text(encoding="utf-8"))
    assert nadeen_cfg["env_version"] == handoff["env_version"], "Online RL env version mismatch"
    assert nadeen_cfg["data_fingerprint"] == handoff["data_fingerprint"], "Online RL data mismatch"

    # 1. Gate -------------------------------------------------------------
    rl_records = build_rl_run_records()
    gate = evaluate_test_gate(
        rl_records, sorted(NON_RL_METHODS),
        env_version=handoff["env_version"], data_fingerprint=handoff["data_fingerprint"],
        mentor_confirmed_three_seeds=True,
    )
    (OUT / "test_gate_status.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    log(f"Gate open: {gate['gate_open']} | counts: {gate['rl_counts']} | blockers: {gate['blockers']}")
    if not gate["gate_open"]:
        raise SystemExit("Test gate closed; aborting before touching the test split.")

    auction_env = load_auction_env_module(env_root)
    import importlib.util
    spec = importlib.util.spec_from_file_location("khaled_cb", Path(env_root) / "baselines" / "classical_baselines.py")
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)

    prep = auction_env.load_preprocessing_config(config)
    schedule = prep["spend_schedule"]
    mbc = float(config["env"]["max_bid_coef"])
    eval_seed = int(config["env"]["eval_seed"])
    classical = json.loads((REPO_ROOT / "results" / "rl-project" / "outputs" / "full" / "results"
                            / "baselines" / "selection.json").read_text(encoding="utf-8"))["selected"]
    adv = json.loads((REPO_ROOT / "results" / "advanced_baselines" / "advanced_baselines_selection.json")
                     .read_text(encoding="utf-8"))["selected"]
    meta = dict(env_version=handoff["env_version"], data_fingerprint=handoff["data_fingerprint"],
                run_config_fingerprint=handoff["run_config_fingerprint"])

    frames: list[pd.DataFrame] = []

    # 2. Non-RL test --------------------------------------------------------
    for b in BUDGET_LEVELS:
        env = auction_env.make_env(config, "test", budget_level=b, budget_mode="hard")
        env_flat = auction_env.make_env(config, "test", budget_level=b, budget_mode="hard", bid_type="flat")
        idx = auction_env.eval_episode_indices(config, "test", len(env.episodes))
        assert len(idx) == 192, f"Expected 192 test episodes, got {len(idx)}"
        lp = adv["lp_pacing"][b]
        bandit = load_bandit_checkpoint(REPO_ROOT / adv["contextual_bandit"][b]["checkpoint"])
        specs = {
            "fixed": (env_flat, lambda p=classical["fixed"][b]: cb.make_constant_policy(p["coef"], mbc)),
            "value_proportional": (env, lambda p=classical["value_proportional"][b]: cb.make_constant_policy(p["coef"], mbc)),
            "pid": (env, lambda p=classical["pid"][b]: cb.make_pid_policy(
                p["base_coef"], p["kp"], p["ki"], p["kd"], schedule, mbc,
                integral_limit=config["baselines"]["pid_integral_limit"])),
            "lp_pacing": (env, lambda c=lp: make_lp_pacing_policy(
                c["alpha_init"], mbc, spend_schedule=schedule, mode=c["mode"], eta=c["eta"],
                scale_mult=c["scale_mult"])),
            "contextual_bandit": (env, lambda bb=bandit: make_frozen_linucb_policy(bb, mbc)),
        }
        for m, (e, mk) in specs.items():
            df = auction_env.evaluate_policy_episodes(e, mk, idx, base_seed=eval_seed)
            df = normalize_episode_results(df, method=m, run_id=f"{m}_{b}_test", split="test",
                                           budget_level=b, reward_type="not_applicable", seed=0,
                                           state_variant="not_applicable", **meta)
            frames.append(df)
            log(f"[test non-RL] {b:6s} {m:18s} conv={df.total_conversions.mean():.3f} "
                f"util={df.budget_utilization.mean():.3f} hard={int(df.hard_budget_violation.sum())}")
        env.close()
        env_flat.close()

    # 3. Offline RL (CQL) test ---------------------------------------------
    off_cfg = json.loads((TEAM / "offline_rl" / "code" / "offline_rl__experiments__offline_cql.json")
                         .read_text(encoding="utf-8"))
    hp = off_cfg["frozen_hyperparameters"]
    status = pd.read_csv(TEAM / "offline_rl" / "code" / "results__offline__run_status.csv")
    status = status.drop_duplicates(subset=["run_id"], keep="last").reset_index(drop=True)

    # 3a. Loading sanity check: reproduce one of Yasmin's recorded validation means exactly.
    chk = status[status.run_id == "CQL_medium_raw_full_seed0"].iloc[0]
    rec = json.loads((TEAM / "offline_rl" / "runs" / chk.run_id / "record.json").read_text(encoding="utf-8"))
    venv = auction_env.make_env(config, "val", budget_level="medium", budget_mode="hard")
    algo = load_cql(TEAM / "offline_rl" / "runs" / chk.run_id / "final_model.d3", hp, venv.observation_space.shape[0])
    vidx = auction_env.select_episode_indices(len(venv.episodes), config["env"]["max_val_episodes"],
                                              off_cfg["validation_seed"])
    vdf = auction_env.evaluate_policy_episodes(venv, lambda a=algo: make_cql_policy(a), vidx,
                                               base_seed=off_cfg["validation_seed"])
    venv.close()
    reproduced, recorded = float(vdf.total_conversions.mean()), float(rec["val"]["mean_total_conversions"])
    log(f"CQL load check (val, {chk.run_id}): reproduced={reproduced:.4f} recorded={recorded:.4f}")
    load_check = {"run_id": chk.run_id, "reproduced_val_mean": reproduced, "recorded_val_mean": recorded,
                  "abs_diff": abs(reproduced - recorded)}

    for b in BUDGET_LEVELS:
        envs = {
            "full": auction_env.make_env(config, "test", budget_level=b, budget_mode="hard", use_budget_features=True),
            "no_budget": auction_env.make_env(config, "test", budget_level=b, budget_mode="hard", use_budget_features=False),
        }
        idx = auction_env.eval_episode_indices(config, "test", len(envs["full"].episodes))
        for _, r in status[status.budget == b].iterrows():
            variant = "no_budget" if "no_budget" in r.state_variant else "full"
            e = envs[variant]
            algo = load_cql(TEAM / "offline_rl" / "runs" / r.run_id / "final_model.d3", hp, e.observation_space.shape[0])
            df = auction_env.evaluate_policy_episodes(e, lambda a=algo: make_cql_policy(a), idx, base_seed=eval_seed)
            df = normalize_episode_results(df, method="offline_rl", run_id=r.run_id, split="test", budget_level=b,
                                           reward_type=r.reward_variant, seed=int(r.seed), state_variant=variant, **meta)
            frames.append(df)
            log(f"[test CQL] {r.run_id:45s} conv={df.total_conversions.mean():.3f} "
                f"util={df.budget_utilization.mean():.3f} hard={int(df.hard_budget_violation.sum())}")
        for e in envs.values():
            e.close()

    # 4. Online RL (Nadeen, delivered) --------------------------------------
    for fname, variant in (("evaluation__test_main_episodes.csv", "full"),
                           ("evaluation__test_state_ablation_episodes.csv", "no_budget")):
        df = pd.read_csv(TEAM / "online_rl" / fname)
        assert (df["split"] == "test").all()
        parts = []
        for name, part in df.groupby("name"):
            assert len(part) == 192, f"{name}: {len(part)} episodes"
            part = part.drop(columns=["split", "name", "budget_level", "reward", "seed"]).copy()
            src = df[df.name == name].iloc[0]
            parts.append(normalize_episode_results(
                part, method="online_rl", run_id=f"SAC_{name}", split="test", budget_level=src.budget_level,
                reward_type=src.reward, seed=int(src.seed), state_variant=variant, **meta))
        frames.extend(parts)

    allep = pd.concat([f[[c for c in KEEP_COLS if c in f.columns]] for f in frames], ignore_index=True)
    for c in ("cpa_violation", "hard_budget_violation"):
        allep[c] = allep[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    v = validate_results(allep)
    log(f"Schema validation: {v}")
    assert v["hard_budget_violations"] == 0, "Hard budget violation in test results!"
    allep.to_csv(OUT / "test_episodes_all_methods.csv", index=False)

    # Common-random-number / episode-set consistency check
    keysets = allep.groupby("run_id").apply(lambda d: tuple(sorted(zip(d.period, d.advertiser))))
    assert keysets.nunique() == 1, "Methods were not evaluated on identical test campaigns"

    main = allep[allep.state_variant != "no_budget"].copy()
    abl = allep[(allep.budget_level == "medium") & (allep.reward_type == "shaped")
                & (allep.method.isin(["online_rl", "offline_rl"]))].copy()

    # 5a. Seed-level RL aggregation (main, full state only)
    rl_main = main[main.method.isin(["online_rl", "offline_rl"])]
    seed_tables = []
    for metric in ("total_conversions", "score", "budget_utilization"):
        t = aggregate_seed_runs(rl_main, metric_col=metric, n_resamples=10000, seed=42)
        seed_tables.append(t.set_index(["method", "budget_level", "reward_type"]))
    seed_summary = pd.concat(seed_tables, axis=1).reset_index()
    seed_summary = seed_summary.loc[:, ~seed_summary.columns.duplicated()]
    seed_summary.to_csv(OUT / "rl_seed_level_summary.csv", index=False)

    # 5b. Campaign-level table: RL averaged across its 3 seeds per campaign
    num_cols = ["total_spend", "total_conversions", "total_expected_conversions", "budget_utilization",
                "overspend", "score", "last_tick", "budget"]
    rl_camp = (rl_main.groupby(["method", "budget_level", "reward_type", "period", "advertiser"], as_index=False)
               .agg({**{c: "mean" for c in num_cols}, "cpa_violation": "mean", "hard_budget_violation": "max"}))
    nonrl = main[main.method.isin(NON_RL_METHODS)].copy()
    nonrl["cpa_violation"] = nonrl["cpa_violation"].astype(float)
    camp = pd.concat([nonrl[["method", "budget_level", "reward_type", "period", "advertiser", "cpa_violation",
                             "hard_budget_violation"] + num_cols], rl_camp], ignore_index=True)
    camp["arm"] = np.where(camp.reward_type == "not_applicable", camp.method,
                           camp.method + "_" + camp.reward_type)
    camp.to_csv(OUT / "test_campaign_level_all_arms.csv", index=False)

    summ = summarize_episodes(camp.drop(columns=["method", "reward_type"]).rename(columns={"arm": "method"}),
                              group_cols=("method", "budget_level"), primary_metric="total_conversions",
                              n_resamples=10000, seed=42)
    summ.to_csv(OUT / "test_summary_all_arms.csv", index=False)

    # 5c. Paired comparisons (same 192 campaigns), vs PID and vs LP pacing
    paired = []
    arms = sorted(camp.arm.unique())
    for b in BUDGET_LEVELS:
        for ref in ("pid", "lp_pacing"):
            ref_df = camp[(camp.arm == ref) & (camp.budget_level == b)]
            for a in arms:
                if a == ref:
                    continue
                a_df = camp[(camp.arm == a) & (camp.budget_level == b)]
                res = compare_methods_paired(a_df, ref_df, metric="total_conversions", n_resamples=10000, seed=42)
                paired.append({"budget_level": b, "arm": a, "reference": ref, **res})
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(OUT / "test_paired_comparisons.csv", index=False)

    # 5d. Failure analysis (episode level, every run kept visible)
    fail = summarize_failures(main, group_cols=("method", "budget_level", "reward_type"))
    fail.to_csv(OUT / "test_failure_analysis.csv", index=False)

    # 5e. State ablation (medium / shaped), separate from main averages
    abl_rows, abl_pairs = [], []
    for m in ("online_rl", "offline_rl"):
        for variant in ("full", "no_budget"):
            part = abl[(abl.method == m) & (abl.state_variant == variant)]
            per_seed = part.groupby("seed")["total_conversions"].mean().to_numpy()
            mean, lo, hi = bootstrap_ci(per_seed, n_resamples=10000, seed=42)
            abl_rows.append({"method": m, "state_variant": variant, "n_seeds": len(per_seed),
                             "total_conversions_mean": mean,
                             "total_conversions_std": float(np.std(per_seed, ddof=1)),
                             "seed_ci_low": lo, "seed_ci_high": hi,
                             "budget_utilization_mean": float(part.budget_utilization.mean()),
                             "cpa_violation_rate": float(part.cpa_violation.mean()),
                             "score_mean": float(part.score.mean())})
        full_c = abl[(abl.method == m) & (abl.state_variant == "full")].groupby(["period", "advertiser"], as_index=False)["total_conversions"].mean()
        red_c = abl[(abl.method == m) & (abl.state_variant == "no_budget")].groupby(["period", "advertiser"], as_index=False)["total_conversions"].mean()
        abl_pairs.append({"method": m, **compare_methods_paired(red_c, full_c, n_resamples=10000, seed=42)})
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT / "test_state_ablation_summary.csv", index=False)
    pd.DataFrame(abl_pairs).to_csv(OUT / "test_state_ablation_paired.csv", index=False)

    # 6. Figures --------------------------------------------------------------
    plot_metric_by_budget(summ, stat="iqm", ylabel="Test Conversions (IQM)",
                          title="Held-out Test (periods 16-19): Conversions IQM ± 95% Bootstrap CI",
                          output_path=FIG / "test_conversions_iqm.png")
    plot_metric_by_budget(summ, stat="mean", ylabel="Test Conversions (Mean)",
                          title="Held-out Test (periods 16-19): Mean Conversions ± 95% Bootstrap CI",
                          output_path=FIG / "test_conversions_mean.png")
    plot_cpa_vs_conversions(summ, title="Held-out Test: Aggregate CPA vs. Mean Conversions",
                            output_path=FIG / "test_cpa_vs_conversions.png")
    plot_utilization_and_violations(summ, title="Held-out Test: Budget Utilization & CPA Violation Rate",
                                    output_path=FIG / "test_utilization_violations.png")
    plot_state_ablation(abl_df, title="Held-out Test State Ablation (Medium / Shaped, 3 seeds ± SD)",
                        output_path=FIG / "test_state_ablation.png")

    (OUT / "run_metadata.json").write_text(json.dumps({
        "split": "test (periods 16-19, 192 campaigns, eval_seed 1000, hard budget)",
        **meta, "max_bid_coef": mbc, "cql_load_check": load_check,
        "online_rl_source": "feature/online-rl@79a5325 (delivered test episodes)",
        "offline_rl_source": "feature/offline-rl@a75aceb (checkpoints evaluated here)",
        "rl_campaign_aggregation": "per-campaign mean over 3 seeds for paired tests; seed-level table separate",
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    log(f"DONE in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
