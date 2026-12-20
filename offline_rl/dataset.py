import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment.environment.auction_env import make_env, select_episode_indices
from online_rl.online_rl.rewards import make_reward_fn


def load_json(path):
    with open(path) as f:
        return json.load(f)


def generate(config, budget_level, reward_name, use_budget_features=True,
             behavior_coef=1.0, behavior_seed=0, output_dir=None):
    reward_params = config.get("rewards")
    if reward_params is None:
        reward_params = load_json(ROOT / "online_rl" / "experiments" / "config.json")["rewards"]
    reward_fn = make_reward_fn(reward_name, reward_params)
    env = make_env(config, "train", budget_level, reward_fn=reward_fn,
                   budget_mode="hard", use_budget_features=use_budget_features)
    episode_indices = select_episode_indices(len(env.episodes), len(env.episodes), behavior_seed)

    observations, actions, rewards, next_observations, terminals = [], [], [], [], []
    episode_sizes = []
    for episode_index in episode_indices:
        obs, info = env.reset(seed=behavior_seed + int(episode_index),
                              options={"episode_index": int(episode_index)})
        episode_size = 0
        while True:
            # Value-proportional behavior: bid coefficient * pValue * CPA.
            # coef_to_action is used so that the stored action matches the Gymnasium action space.
            from environment.environment.auction_env import coef_to_action
            action = np.array([coef_to_action(behavior_coef, env.max_bid_coef)], dtype=np.float32)
            next_obs, reward, terminated, truncated, info = env.step(action)
            observations.append(obs.astype(np.float32))
            actions.append(action.astype(np.float32))
            rewards.append(np.float32(reward))
            next_observations.append(next_obs.astype(np.float32))
            terminals.append(np.float32(1.0 if (terminated or truncated) else 0.0))
            episode_size += 1
            obs = next_obs
            if terminated or truncated:
                break
        episode_sizes.append(episode_size)
    env.close()

    observations = np.stack(observations)
    actions = np.stack(actions)
    rewards = np.asarray(rewards, dtype=np.float32)
    next_observations = np.stack(next_observations)
    terminals = np.asarray(terminals, dtype=np.float32)

    output_dir = Path(output_dir or ROOT / "offline_rl" / "data" / "transitions")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"behavior_value_coef_{behavior_coef:g}_{budget_level}_{reward_name}_{'full_state' if use_budget_features else 'no_budget_features'}"
    path = output_dir / f"{name}.npz"
    np.savez_compressed(path, observations=observations, actions=actions, rewards=rewards,
                        next_observations=next_observations, terminals=terminals)
    manifest = {
        "path": str(path), "transitions": int(len(rewards)), "episodes": int(len(episode_sizes)),
        "episode_lengths_mean": float(np.mean(episode_sizes)), "episode_lengths_max": int(max(episode_sizes)),
        "budget_level": budget_level, "reward": reward_name,
        "state_variant": "full" if use_budget_features else "no_budget_features",
        "behavior_policy": "value-proportional",
        "behavior_coef": float(behavior_coef), "behavior_seed": int(behavior_seed),
        "observation_shape": list(observations.shape), "action_shape": list(actions.shape)
    }
    manifest_path = output_dir / f"{name}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff-config", required=True)
    parser.add_argument("--budget", choices=["low", "medium", "high"], required=True)
    parser.add_argument("--reward", choices=["raw", "shaped"], required=True)
    parser.add_argument("--no-budget-features", action="store_true")
    parser.add_argument("--behavior-coef", type=float, default=1.0)
    parser.add_argument("--behavior-seed", type=int, default=0)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    config = load_json(args.handoff_config)
    manifest = generate(config, args.budget, args.reward,
                         use_budget_features=not args.no_budget_features,
                         behavior_coef=args.behavior_coef,
                         behavior_seed=args.behavior_seed,
                         output_dir=args.output_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
