"""Helpers for Nadeen's online RL notebook: experiment identity, training with resume, evaluation.

Online RL here means learning by interaction with the AuctionNet replay environment, not a live ad market.

Resume limitations: a resumed run continues from the last valid checkpoint (model weights, optimizer state,
num_timesteps and, for SAC, the replay buffer) but not from the exact environment and random-number
state, so it is not bit-identical to an uninterrupted run.
Restart rule: a checkpoint is used only if the model loads, its spaces match the environment and (SAC) its
replay buffer loads with the expected size. If no checkpoint passes, the run restarts from step 0: its
checkpoints and training log are deleted and "restarts" is increased in record.json.
"""
import glob
import os
import shutil
import time
import traceback

import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, ConvertCallback
from stable_baselines3.common.monitor import Monitor, load_results

from environment.auction_env import (ENV_VERSION, eval_episode_indices, evaluate_policy_episodes, fingerprint,
                                     load_json, make_env, save_json)
from online_rl.rewards import make_reward_fn

RL_CODE_VERSION = "2026-12-14"
ALGORITHMS = {"PPO": PPO, "SAC": SAC}
MONITOR_KEYS = ("total_conversions", "total_spend", "budget_utilization", "score")
ENV_KEYS = ["price_source", "max_bid_coef", "min_remaining_budget", "soft_spend_cap", "budget_levels",
            "max_val_episodes", "max_test_episodes", "episode_subset_seed", "eval_seed"]
REWARD_KEYS = {"raw": ["normalize", "use_expected"],
               "shaped": ["normalize", "use_expected", "target_utilization", "underspend_coef", "cpa_coef"],
               "soft": ["normalize", "use_expected", "overspend_coef"]}


def experiment_identity(config, algo, hyperparams, seed, budget_level, reward_name, reward_params, timesteps,
                        budget_mode="hard", use_budget_features=True):
    return {
        "mode": config["mode"],
        "data_fingerprint": config["data_fingerprint"],
        "env": {key: config["env"][key] for key in ENV_KEYS},
        "env_version": ENV_VERSION,
        "rl_code_version": RL_CODE_VERSION,
        "algorithm": algo,
        "hyperparams": hyperparams,
        "seed": seed,
        "budget_level": budget_level,
        "reward": reward_name,
        "reward_params": {key: reward_params[key] for key in REWARD_KEYS[reward_name]},
        "budget_mode": budget_mode,
        "use_budget_features": use_budget_features,
        "timesteps": timesteps,
    }


def run_dir_for(base_dir, name, identity):
    return os.path.join(base_dir, "{}_{}".format(name, fingerprint(identity)))


def new_record(identity, run_dir):
    return {"fingerprint": fingerprint(identity), "identity": identity, "run_dir": run_dir, "status": "running",
            "trained": False, "train_seconds": 0.0, "timesteps_done": 0, "restarts": 0}


def record_complete(record, split="val"):
    if record is None or record.get("status") != "done" or split not in record:
        return False
    model_path = os.path.join(record["run_dir"], "final_model.zip")
    episodes_path = os.path.join(record["run_dir"], "episodes.csv")
    if not os.path.isfile(model_path) or os.path.getsize(model_path) == 0 or not os.path.isfile(episodes_path):
        return False
    episodes = pd.read_csv(episodes_path, usecols=["split"])
    return int((episodes["split"] == split).sum()) == record[split]["episodes"]


def load_record(run_dir, identity):
    path = os.path.join(run_dir, "record.json")
    if not os.path.exists(path):
        return None
    record = load_json(path)
    if record.get("fingerprint") != fingerprint(identity):
        return None
    return record


def make_rl_env(config, split, identity, monitor_path=None, resume=False):
    if (identity["reward"] == "soft") != (identity["budget_mode"] == "soft"):
        raise ValueError("The soft reward is only used with the soft-budget environment, and vice versa.")
    reward_fn = make_reward_fn(identity["reward"], identity["reward_params"])
    env = make_env(config, split, identity["budget_level"], reward_fn=reward_fn,
                   budget_mode=identity["budget_mode"], use_budget_features=identity["use_budget_features"])
    if monitor_path is not None:
        env = Monitor(env, monitor_path, info_keywords=MONITOR_KEYS, override_existing=not resume)
    return env


def make_model(identity, env, device):
    params = dict(identity["hyperparams"])
    net_arch = params.pop("net_arch", [64, 64])
    return ALGORITHMS[identity["algorithm"]]("MlpPolicy", env, seed=identity["seed"],
                                             policy_kwargs={"net_arch": net_arch}, device=device, verbose=0, **params)


def checkpoint_list(checkpoint_dir):
    items = []
    for path in glob.glob(os.path.join(checkpoint_dir, "model_*_steps.zip")):
        items.append((int(os.path.basename(path).split("_")[-2]), path))
    return sorted(items, reverse=True)


def trim_monitor(path, steps):
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    kept = []
    total = 0
    for line in lines[2:]:
        total += int(line.split(",")[1])
        if total > steps:
            break
        kept.append(line)
    with open(path, "w") as f:
        f.writelines(lines[:2] + kept)


def load_checkpoint(identity, path, steps, checkpoint_dir, spaces, device):
    algo = identity["algorithm"]
    try:
        model = ALGORITHMS[algo].load(path, device=device)
        if model.num_timesteps != steps or model.num_timesteps > identity["timesteps"]:
            raise ValueError("unexpected timestep count")
        if model.observation_space != spaces[0] or model.action_space != spaces[1]:
            raise ValueError("observation or action space differs")
        if algo == "SAC":
            buffer_path = os.path.join(checkpoint_dir, "model_replay_buffer_{}_steps.pkl".format(steps))
            model.load_replay_buffer(buffer_path)
            if model.replay_buffer.size() != min(steps, model.buffer_size):
                raise ValueError("replay buffer size does not match the checkpoint")
        return model
    except Exception as error:
        print("Checkpoint not usable:", os.path.basename(path), "-", error)
        return None


def restart_run(run_dir, record):
    shutil.rmtree(os.path.join(run_dir, "checkpoints"), ignore_errors=True)
    for name in ["train.monitor.csv", "final_model.zip"]:
        if os.path.exists(os.path.join(run_dir, name)):
            os.remove(os.path.join(run_dir, name))
    record.update({"trained": False, "train_seconds": 0.0, "timesteps_done": 0,
                   "restarts": record.get("restarts", 0) + 1})


def train_run(config, identity, run_dir, device="cpu"):
    algo = identity["algorithm"]
    record_path = os.path.join(run_dir, "record.json")
    final_path = os.path.join(run_dir, "final_model.zip")
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    monitor_csv = os.path.join(run_dir, "train.monitor.csv")
    record = load_record(run_dir, identity)
    if record is not None and record["trained"] and os.path.exists(final_path):
        try:
            model = ALGORITHMS[algo].load(final_path, device=device)
            if model.num_timesteps >= identity["timesteps"]:
                return model, record
        except Exception as error:
            print("Final model not usable:", error)
    if record is None:
        record = new_record(identity, run_dir)
    record["status"] = "running"
    record.pop("val", None)
    record.pop("test", None)

    plain_env = make_rl_env(config, "train", identity)
    spaces = (plain_env.observation_space, plain_env.action_space)
    plain_env.close()
    model = None
    for steps, path in checkpoint_list(checkpoint_dir):
        model = load_checkpoint(identity, path, steps, checkpoint_dir, spaces, device)
        if model is not None:
            print("Resuming from checkpoint:", steps)
            break
    resume = model is not None
    if not resume and (record["timesteps_done"] > 0 or os.path.exists(checkpoint_dir) or os.path.exists(monitor_csv)):
        print("No usable checkpoint: restarting this run from step 0.")
        restart_run(run_dir, record)
    if resume:
        trim_monitor(monitor_csv, model.num_timesteps)
    env = make_rl_env(config, "train", identity, monitor_path=os.path.join(run_dir, "train"), resume=resume)
    if resume:
        model.set_env(env)
    else:
        model = make_model(identity, env, device)

    freq = config["online_rl"]["checkpoint_freq"]
    previous_seconds = record["train_seconds"]
    start = time.time()

    def save_time(locals_, globals_):
        steps = locals_["self"].num_timesteps
        if steps % freq == 0:
            record["train_seconds"] = previous_seconds + time.time() - start
            record["timesteps_done"] = steps
            save_json(record, record_path)
        return True

    remaining = identity["timesteps"] - model.num_timesteps
    if remaining > 0:
        callback = CallbackList([
            CheckpointCallback(save_freq=freq, save_path=checkpoint_dir, name_prefix="model",
                               save_replay_buffer=(algo == "SAC")),
            ConvertCallback(save_time),
        ])
        model.learn(total_timesteps=remaining, callback=callback, reset_num_timesteps=not resume)
    record["train_seconds"] = previous_seconds + time.time() - start
    record["timesteps_done"] = int(model.num_timesteps)
    model.save(final_path)
    ALGORITHMS[algo].load(final_path, device=device)
    record["trained"] = True
    save_json(record, record_path)
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    env.close()
    return model, record


def load_model(record, device="cpu"):
    return ALGORITHMS[record["identity"]["algorithm"]].load(os.path.join(record["run_dir"], "final_model.zip"), device=device)


def model_policy_factory(model):
    def make_policy():
        def policy(obs, info):
            action, _ = model.predict(obs, deterministic=True)
            return action
        return policy
    return make_policy


def evaluate_model(config, model, split, identity):
    env = make_env(config, split, identity["budget_level"], budget_mode=identity["budget_mode"],
                   use_budget_features=identity["use_budget_features"])
    indices = eval_episode_indices(config, split, len(env.episodes))
    results = evaluate_policy_episodes(env, model_policy_factory(model), indices, config["env"]["eval_seed"])
    env.close()
    return results


def summarize_episodes(results):
    conversions = results["total_conversions"].sum()
    return {
        "episodes": len(results),
        "total_conversions": float(results["total_conversions"].mean()),
        "total_expected_conversions": float(results["total_expected_conversions"].mean()),
        "total_spend": float(results["total_spend"].mean()),
        "budget_utilization": float(results["budget_utilization"].mean()),
        "aggregate_cpa": float(results["total_spend"].sum() / conversions) if conversions > 0 else None,
        "cpa_violation_rate": float(results["cpa_violation"].mean()),
        "score": float(results["score"].mean()),
        "overspend": float(results["overspend"].mean()),
        "overspend_episode_rate": float((results["overspend"] > 0).mean()),
        "hard_budget_violations": int(results["hard_budget_violation"].sum()),
    }


def save_episode_results(results, run_dir, split):
    path = os.path.join(run_dir, "episodes.csv")
    results = results.assign(split=split)
    if os.path.exists(path):
        old = pd.read_csv(path)
        results = pd.concat([old[old["split"] != split], results], ignore_index=True)
    results.to_csv(path, index=False)


def run_experiment(config, base_dir, name, identity, device="cpu"):
    run_dir = run_dir_for(base_dir, name, identity)
    record = load_record(run_dir, identity)
    if record_complete(record, "val"):
        return record
    try:
        model, record = train_run(config, identity, run_dir, device)
        results = evaluate_model(config, model, "val", identity)
        save_episode_results(results, run_dir, "val")
        record["val"] = summarize_episodes(results)
        record.pop("test", None)
        record["status"] = "done"
        record.pop("error", None)
    except Exception:
        record = load_record(run_dir, identity) or new_record(identity, run_dir)
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        print("FAILED:", name)
        print(record["error"][-1500:])
    save_json(record, os.path.join(run_dir, "record.json"))
    return record


def evaluate_test(config, record, device="cpu"):
    if not record_complete(record, "val") or record_complete(record, "test"):
        return record
    model = load_model(record, device)
    results = evaluate_model(config, model, "test", record["identity"])
    save_episode_results(results, record["run_dir"], "test")
    record["test"] = summarize_episodes(results)
    save_json(record, os.path.join(record["run_dir"], "record.json"))
    return record


def training_history(run_dir):
    return load_results(run_dir)
