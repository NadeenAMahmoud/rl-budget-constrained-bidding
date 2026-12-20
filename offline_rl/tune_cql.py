import csv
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

import d3rlpy
from d3rlpy.algos import CQLConfig
from d3rlpy.dataset import MDPDataset
from environment.environment.auction_env import make_env, select_episode_indices
from online_rl.online_rl.rewards import make_reward_fn


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dataset_path(reward):
    return ROOT / "offline_rl" / "data" / "transitions" / f"behavior_value_coef_1_medium_{reward}_full_state.npz"


def evaluate(config, algo, reward):
    reward_fn = make_reward_fn(reward, config["rewards"])
    env = make_env(config, "val", "medium", reward_fn=reward_fn,
                   budget_mode="hard", use_budget_features=True)
    indices = select_episode_indices(len(env.episodes), config["env"].get("max_val_episodes", len(env.episodes)), 1000)
    rows = []
    for episode_index in indices:
        obs, info = env.reset(seed=1000 + int(episode_index),
                              options={"episode_index": int(episode_index)})
        episode_reward = 0.0
        while True:
            action = algo.predict(obs.reshape(1, -1))[0]
            obs, reward_value, terminated, truncated, info = env.step(action)
            episode_reward += float(reward_value)
            if terminated or truncated:
                break
        rows.append({"episode_index": int(episode_index),
                     "total_conversions": info["total_conversions"],
                     "total_spend": info["total_spend"],
                     "budget_utilization": info["budget_utilization"],
                     "cpa": info["cpa"],
                     "hard_budget_violations": int(info["hard_budget_violation"]),
                     "episode_reward": episode_reward})
    env.close()
    df = pd.DataFrame(rows)
    return {
        "episodes": int(len(df)),
        "mean_total_conversions": float(df["total_conversions"].mean()),
        "mean_total_spend": float(df["total_spend"].mean()),
        "mean_budget_utilization": float(df["budget_utilization"].mean()),
        "hard_budget_violations": int(df["hard_budget_violations"].sum()),
    }


def main():
    handoff_path = Path("handoff/extracted/rl-project/outputs/full/run_config_offline.json")
    offline_path = ROOT / "offline_rl" / "experiments" / "offline_cql.json"
    config = load_json(handoff_path)
    offline = load_json(offline_path)

    grid = []
    for conservative_weight in offline["tuning_grid"]["conservative_weight"]:
        for actor_lr in offline["tuning_grid"]["actor_learning_rate"]:
            grid.append({"conservative_weight": conservative_weight,
                         "actor_learning_rate": actor_lr,
                         "critic_learning_rate": 0.0003,
                         "batch_size": 256,
                         "gamma": 0.99,
                         "n_action_samples": 10,
                         "n_critics": 2,
                         "tau": 0.005})

    tuning_timesteps = 50000
    tuning_dir = ROOT / "results" / "offline" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    status_path = tuning_dir / "tuning_status.csv"
    with open(status_path, "w", newline="") as f:
        csv.writer(f).writerow(["run_id", "status", "reward", "seed", "conservative_weight", "actor_learning_rate", "mean_total_conversions", "hard_budget_violations", "error"])

    records = []
    for reward in ("raw", "shaped"):
        ds_path = dataset_path(reward)
        data = np.load(ds_path)
        dataset = MDPDataset(observations=data["observations"], actions=data["actions"],
                             rewards=data["rewards"], terminals=data["terminals"])
        for hp in grid:
            run_id = f"tune_medium_{reward}_c{hp['conservative_weight']}_lr{hp['actor_learning_rate']}_seed0"
            run_dir = tuning_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            record_path = run_dir / "record.json"
            model_path = run_dir / "final_model.d3"
            curve_path = run_dir / "training_curves.csv"
            try:
                d3rlpy.seed(0)
                algo = CQLConfig(batch_size=hp["batch_size"], gamma=hp["gamma"],
                                 actor_learning_rate=hp["actor_learning_rate"],
                                 critic_learning_rate=hp["critic_learning_rate"],
                                 conservative_weight=hp["conservative_weight"],
                                 n_action_samples=hp["n_action_samples"],
                                 n_critics=hp["n_critics"], tau=hp["tau"]).create(device=os.getenv("CQL_DEVICE", "cpu"))
                start = time.time()
                metrics = algo.fit(dataset, n_steps=tuning_timesteps,
                                   n_steps_per_epoch=5000, logging_steps=500,
                                   show_progress=False)
                rows = [{"step": int(step), **{str(k): float(v) for k, v in values.items()}}
                        for step, values in metrics]
                if rows:
                    pd.DataFrame(rows).to_csv(curve_path, index=False)
                algo.save_model(str(model_path))
                val = evaluate(config, algo, reward)
                record = {"run_id": run_id, "status": "done", "algorithm": "CQL",
                          "reward_variant": reward, "seed": 0,
                          "budget_level": "medium", "hyperparameters": hp,
                          "timesteps": tuning_timesteps, "train_seconds": time.time() - start,
                          "val": val}
                with open(record_path, "w") as f:
                    json.dump(record, f, indent=2)
                row = [run_id, "done", reward, 0, hp["conservative_weight"], hp["actor_learning_rate"],
                       val["mean_total_conversions"], val["hard_budget_violations"], ""]
            except Exception as error:
                record = {"run_id": run_id, "status": "unfinished", "error": str(error)}
                with open(record_path, "w") as f:
                    json.dump(record, f, indent=2)
                row = [run_id, "unfinished", reward, 0, hp["conservative_weight"], hp["actor_learning_rate"], "", "", str(error)]
            records.append(record)
            with open(status_path, "a", newline="") as f:
                csv.writer(f).writerow(row)

    pd.DataFrame(records).to_json(tuning_dir / "tuning_records.json", orient="records", indent=2)
    completed = [r for r in records if r.get("status") == "done"]
    if not completed:
        raise RuntimeError("No tuning run completed")
    best = max(completed, key=lambda r: r["val"]["mean_total_conversions"])
    frozen = dict(best["hyperparameters"])
    offline["frozen_hyperparameters"] = frozen
    offline["frozen_hyperparameters_status"] = "frozen_by_validation_tuning"
    offline["frozen_selection"] = {
        "run_id": best["run_id"], "reward_variant": best["reward_variant"],
        "seed": best["seed"], "metric": "mean_total_conversions",
        "mean_total_conversions": best["val"]["mean_total_conversions"],
        "hard_budget_violations": best["val"]["hard_budget_violations"]
    }
    with open(offline_path, "w") as f:
        json.dump(offline, f, indent=2)
    print(json.dumps(offline["frozen_selection"], indent=2))


if __name__ == "__main__":
    main()
