import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from d3rlpy.algos import CQLConfig
from d3rlpy.dataset import MDPDataset


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_dataset(path):
    data = np.load(path)
    return MDPDataset(
        observations=data["observations"], actions=data["actions"],
        rewards=data["rewards"], terminals=data["terminals"])


def train(dataset_path, output_dir, seed, timesteps, conservative_weight,
          actor_learning_rate=1e-4, critic_learning_rate=3e-4, batch_size=256,
          gamma=0.99, resume=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(dataset_path)
    config = CQLConfig(batch_size=batch_size, gamma=gamma,
                       actor_learning_rate=actor_learning_rate,
                       critic_learning_rate=critic_learning_rate,
                       conservative_weight=conservative_weight)
    algo = config.create(device="cpu")

    model_path = output_dir / "final_model.d3"
    curve_path = output_dir / "training_curves.csv"
    if resume and model_path.exists():
        algo.load_model(str(model_path))
        return algo, []

    curve_rows = []
    def epoch_callback(algo_obj, epoch, total_step):
        curve_rows.append({"step": int(total_step), "epoch": int(epoch)})

    metrics = algo.fit(dataset, n_steps=int(timesteps), n_steps_per_epoch=5000,
                       logging_steps=500, save_interval=1,
                       epoch_callback=epoch_callback, show_progress=True)

    algo.save_model(str(model_path))
    metric_rows = []
    for step, values in metrics:
        row = {"step": int(step)}
        row.update({str(k): float(v) for k, v in values.items()})
        metric_rows.append(row)
    if metric_rows:
        keys = list(metric_rows[0].keys())
        with open(curve_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(metric_rows)
    return algo, metric_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--conservative-weight", type=float, default=5.0)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    _, metrics = train(args.dataset, args.output_dir, args.seed, args.timesteps,
                       args.conservative_weight, args.actor_lr, args.critic_lr,
                       args.batch_size, args.gamma)
    print(json.dumps({"model": str(Path(args.output_dir) / "final_model.d3"),
                      "curves": len(metrics)}))


if __name__ == "__main__":
    main()
