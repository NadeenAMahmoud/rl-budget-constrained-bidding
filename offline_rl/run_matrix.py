import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from d3rlpy.dataset import MDPDataset
from d3rlpy.algos import CQLConfig
from environment.environment.auction_env import make_env, select_episode_indices
from online_rl.online_rl.rewards import make_reward_fn


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dataset_path(root, budget, reward, state_variant):
    suffix = "full_state" if state_variant == "full" else "no_budget_features"
    return root / "offline_rl" / "data" / "transitions" / (
        f"behavior_value_coef_1_{budget}_{reward}_{suffix}.npz")


def run_name(budget, reward, state_variant, seed):
    return f"CQL_{budget}_{reward}_{state_variant}_seed{seed}"


def run_one(handoff_config, offline_config, budget, reward, state_variant, seed,
            output_root, resume=True, timesteps=None):
    config = load_json(handoff_config)
    ds_path = dataset_path(ROOT, budget, reward, state_variant)
    if not ds_path.exists():
        raise FileNotFoundError(f"Transition dataset missing: {ds_path}. Generate it first.")

    run_dir = output_root / run_name(budget, reward, state_variant, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    record_path = run_dir / "record.json"
    model_path = run_dir / "final_model.d3"
    if resume and record_path.exists() and model_path.exists():
        old_record = load_json(record_path)
        if old_record.get("status") == "done":
            return old_record

    data = np.load(ds_path)
    dataset = MDPDataset(observations=data["observations"], actions=data["actions"],
                         rewards=data["rewards"], terminals=data["terminals"])
    hp = offline_config["frozen_hyperparameters"]
    import d3rlpy
    d3rlpy.seed(seed)
    algo = CQLConfig(batch_size=hp["batch_size"], gamma=hp["gamma"],
                     actor_learning_rate=hp["actor_learning_rate"],
                     critic_learning_rate=hp["critic_learning_rate"],
                     conservative_weight=hp["conservative_weight"],
                     n_action_samples=hp["n_action_samples"],
                     n_critics=hp["n_critics"],
                     tau=hp["tau"]).create(device=os.getenv("CQL_DEVICE", "cpu"))

    curve_path = run_dir / "training_curves.csv"
    started = time.time()
    record = {"status": "running", "algorithm": "CQL", "seed": seed,
              "budget": budget, "reward_variant": reward,
              "state_variant": state_variant,
              "config": hp, "run_dir": str(run_dir), "timesteps_done": 0,
              "train_seconds": 0.0}
    if resume and record_path.exists() and model_path.exists():
        try:
            old_record = load_json(record_path)
            if old_record.get("timesteps_done", 0) > 0:
                record = old_record
                algo.load_model(str(model_path))
        except Exception:
            record["timesteps_done"] = 0

    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)

    target_steps = timesteps or offline_config["train_timesteps"]
    completed_steps = int(record.get("timesteps_done", 0))
    interval = offline_config["curve_interval_steps"]
    all_rows = []
    if curve_path.exists():
        try:
            all_rows = pd.read_csv(curve_path).to_dict("records")
        except Exception:
            all_rows = []

    while completed_steps < target_steps:
        chunk = min(interval, target_steps - completed_steps)
        metrics = algo.fit(dataset, n_steps=chunk,
                           n_steps_per_epoch=chunk,
                           logging_steps=min(500, chunk),
                           show_progress=False)
        completed_steps += chunk
        print(f"[{run_name(budget, reward, state_variant, seed)}] Training step {completed_steps}/{target_steps}", flush=True)
        all_rows.extend({"step": int(completed_steps), **{str(k): float(v) for k, v in values.items()}}
                        for step, values in metrics)
        algo.save_model(str(model_path))
        record["timesteps_done"] = completed_steps
        record["train_seconds"] = float(time.time() - started) + float(record.get("train_seconds", 0.0))
        with open(record_path, "w") as f:
            json.dump(record, f, indent=2)
    if all_rows:
        pd.DataFrame(all_rows).drop_duplicates(subset=["step"], keep="last").to_csv(curve_path, index=False)

    # Validation-only policy rollouts; held-out test is never loaded or evaluated here.
    reward_fn = make_reward_fn(reward, config["rewards"])
    env = make_env(config, "val", budget, reward_fn=reward_fn, budget_mode="hard",
                   use_budget_features=(state_variant == "full"))
    indices = select_episode_indices(len(env.episodes), config["env"].get("max_val_episodes", len(env.episodes)),
                                    offline_config["validation_seed"])
    summaries = []
    for episode_index in indices:
        obs, info = env.reset(seed=offline_config["validation_seed"] + int(episode_index),
                              options={"episode_index": int(episode_index)})
        episode_reward = 0.0
        while True:
            action = algo.predict(obs.reshape(1, -1))[0]
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            if terminated or truncated:
                break
        summaries.append({"episode_index": int(episode_index), "total_conversions": info["total_conversions"],
                          "total_spend": info["total_spend"], "budget_utilization": info["budget_utilization"],
                          "cpa": info["cpa"], "hard_budget_violations": int(info["hard_budget_violation"]),
                          "episode_reward": episode_reward})
    env.close()
    val_df = pd.DataFrame(summaries)
    val_summary = {
        "split": "val", "episodes": int(len(val_df)),
        "mean_total_conversions": float(val_df["total_conversions"].mean()),
        "mean_total_spend": float(val_df["total_spend"].mean()),
        "mean_budget_utilization": float(val_df["budget_utilization"].mean()),
        "hard_budget_violations": int(val_df["hard_budget_violations"].sum())
    }
    val_df.to_csv(run_dir / "validation_episodes.csv", index=False)

    record.update({"status": "done", "trained": True,
                   "model_checkpoint": str(model_path), "training_curves": str(curve_path),
                   "train_seconds": float(time.time() - started), "val": val_summary})
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    return record


def ensure_status_header(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["run_id", "status", "algorithm", "seed", "budget",
                                    "reward_variant", "state_variant", "model_checkpoint",
                                    "training_curves", "record", "error"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff-config", required=True)
    parser.add_argument("--offline-config", default="offline_rl/experiments/offline_cql.json")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    offline_config = load_json(args.offline_config)
    output_root = ROOT / "results" / "offline"
    status_path = output_root / "run_status.csv"
    ensure_status_header(status_path)

    runs = []
    if args.pilot:
        runs = [("medium", "raw", "full", 0)]
    else:
        for seed in offline_config["seeds"]:
            for budget in offline_config["budgets"]:
                for reward in offline_config["reward_variants"]:
                    runs.append((budget, reward, "full", seed))
            if seed == 0:
                runs.append(("medium", "shaped", "no_budget_features", 0))
                runs.append(("medium", "shaped", "no_budget_features", 1))
                runs.append(("medium", "shaped", "no_budget_features", 2))

    matrix_start = time.time()
    for run_position, (budget, reward, state_variant, seed) in enumerate(runs, start=1):
        run_id = run_name(budget, reward, state_variant, seed)
        try:
            record = run_one(args.handoff_config, offline_config, budget, reward,
                             state_variant, seed, output_root,
                             timesteps=(offline_config["pilot"]["timesteps"] if args.pilot else None))
            row = [run_id, record["status"], "CQL", seed, budget, reward, state_variant,
                   record.get("model_checkpoint", ""), record.get("training_curves", ""),
                   str(output_root / run_id / "record.json"), ""]
        except Exception as error:
            run_dir = output_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            record_path = run_dir / "record.json"
            record = {"status": "unfinished", "algorithm": "CQL", "seed": seed,
                      "budget": budget, "reward_variant": reward,
                      "state_variant": state_variant, "error": str(error)}
            with open(record_path, "w") as f:
                json.dump(record, f, indent=2)
            row = [run_id, "unfinished", "CQL", seed, budget, reward, state_variant,
                   "", "", str(record_path), str(error)]

        with open(status_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        per_run = output_root / "per_run_records.csv"
        rows = []
        if per_run.exists():
            rows = pd.read_csv(per_run).to_dict("records")
        row_record = {"run_id": run_id, "algorithm": "CQL", "seed": seed,
                      "budget_level": budget, "reward_variant": reward,
                      "state_variant": state_variant,
                      "status": row[1], "split": "val"}
        if row[1] == "done":
            row_record.update(load_json(row[9]).get("val", {}))
        rows.append(row_record)
        pd.DataFrame(rows).drop_duplicates(subset=["run_id"], keep="last").to_csv(per_run, index=False)

        if status_path.exists():
            status_df = pd.read_csv(status_path)
            status_df.drop_duplicates(subset=["run_id"], keep="last").to_csv(status_path, index=False)

        completed_count = int(pd.read_csv(status_path)["status"].eq("done").sum()) if status_path.exists() else 0
        total_count = len(runs)
        elapsed = time.time() - matrix_start
        eta = elapsed * (total_count - run_position) / max(run_position, 1)
        print(f"[Progress] Run {run_position}/{total_count} | done={completed_count}/{total_count} ({100.0 * completed_count / total_count:.1f}%) | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
