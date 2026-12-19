"""Gymnasium wrapper around an AuctionNet replay auction.

Auction rule based on strategy_train_env/bidding_train_env/offline_eval/offline_env.py of the official
AuctionNet repository: the advertiser wins an opportunity when bid >= price, pays the price, and a
conversion is sampled from clip(Normal(pValue, pValueSigma), 0, 1). Competitor bids are replayed (fixed).

price_source:
- "official_lwc": price = logged leastWinningCost (the official offline evaluation rule).
- "competitor": price = 3rd highest bid of the other advertisers. This is a project modification
  (see 02 preprocessing); it is NOT the official offline evaluation.
Both ignore slot exposure probabilities and charge one price per won opportunity, as the official offline rule does.
"""
import hashlib
import json
import os
from collections import OrderedDict

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

ENV_VERSION = "2026-12-18"
PERIOD_ARRAYS = ["pValue", "pValueSigma", "price", "leastWinningCost", "tick_start"]

OBS_NAMES = [
    "time_left",
    "budget_left_ratio",
    "remaining_budget_ref",
    "last_spend_ref",
    "last_value_ref",
    "total_value_ref",
    "current_value_ref",
    "current_traffic",
    "last_price_ratio",
    "last_win_rate",
    "last_action",
]
BUDGET_FEATURES = ["budget_left_ratio", "remaining_budget_ref", "last_spend_ref"]
OBS_LIMIT = 10.0


def fingerprint(data):
    # short hash of a json-serializable object
    text = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def action_to_coef(action, max_bid_coef):
    # map [-1, 1] to [0, max_bid_coef]
    return (float(action) + 1.0) / 2.0 * max_bid_coef


def coef_to_action(coef, max_bid_coef):
    action = 2.0 * float(coef) / max_bid_coef - 1.0
    return float(np.clip(action, -1.0, 1.0))


def official_score(conversions, spend, cpa_target):
    # AuctionNet PlayerAnalysis._get_score_neurips
    if conversions <= 0:
        return 0.0
    cpa = spend / conversions
    penalty = 1.0
    if cpa > cpa_target:
        penalty = (cpa_target / (cpa + 1e-10)) ** 2
    return conversions * penalty


def load_period_arrays(period_dir):
    # memory-mapped: rows are read from disk only when used
    return {name: np.load(os.path.join(period_dir, name + ".npy"), mmap_mode="r") for name in PERIOD_ARRAYS}


class AuctionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episodes, budget_scale=1.0, budget_mode="hard", reward_fn=None,
                 use_budget_features=True, bid_type="value", max_bid_coef=3.0, flat_pvalue=None,
                 traffic_ref=10000.0, price_source="competitor", soft_spend_cap=1.5,
                 min_remaining_budget=0.1, num_ticks=48, cache_size=8):
        super().__init__()
        if len(episodes) == 0:
            raise ValueError("No episodes given.")
        if budget_mode not in ["hard", "soft"]:
            raise ValueError("budget_mode must be 'hard' or 'soft'.")
        if bid_type not in ["value", "flat"]:
            raise ValueError("bid_type must be 'value' or 'flat'.")
        if bid_type == "flat" and flat_pvalue is None:
            raise ValueError("flat bidding needs flat_pvalue.")
        if price_source not in ["competitor", "official_lwc"]:
            raise ValueError("price_source must be 'competitor' or 'official_lwc'.")
        if not np.isfinite(max_bid_coef) or max_bid_coef <= 0:
            raise ValueError("max_bid_coef must be a positive finite number.")

        # episodes: list of dicts with period_dir, row, period, advertiser, budget, cpa
        self.episodes = list(episodes)
        self.budget_scale = budget_scale
        self.budget_mode = budget_mode
        self.reward_fn = reward_fn
        self.use_budget_features = use_budget_features
        self.bid_type = bid_type
        self.max_bid_coef = max_bid_coef
        self.flat_pvalue = flat_pvalue
        self.traffic_ref = traffic_ref
        self.price_source = price_source
        self.soft_spend_cap = soft_spend_cap
        self.min_remaining_budget = min_remaining_budget
        self.num_ticks = num_ticks
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.period_arrays = {}

        if use_budget_features:
            self.obs_names = list(OBS_NAMES)
        else:
            self.obs_names = [name for name in OBS_NAMES if name not in BUDGET_FEATURES]
        self.obs_index = [OBS_NAMES.index(name) for name in self.obs_names]

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-OBS_LIMIT, high=OBS_LIMIT,
                                            shape=(len(self.obs_names),), dtype=np.float32)

    def get_episode(self, index):
        # bounded cache: keeps at most cache_size episodes (0 disables caching)
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        meta = self.episodes[index]
        period_dir = meta["period_dir"]
        if period_dir not in self.period_arrays:
            self.period_arrays[period_dir] = load_period_arrays(period_dir)
        arrays = self.period_arrays[period_dir]
        row = int(meta["row"])
        episode = {
            "pValue": np.array(arrays["pValue"][row], dtype=np.float32),
            "pValueSigma": np.array(arrays["pValueSigma"][row], dtype=np.float32),
            "price": np.array(arrays["price"][row], dtype=np.float32),
            "leastWinningCost": np.array(arrays["leastWinningCost"], dtype=np.float32),
            "tick_start": np.array(arrays["tick_start"], dtype=np.int64),
            "budget": float(meta["budget"]),
            "cpa": float(meta["cpa"]),
            "period": int(meta["period"]),
            "advertiser": int(meta["advertiser"]),
        }
        if self.cache_size > 0:
            self.cache[index] = episode
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return episode

    def close(self):
        self.cache.clear()
        self.period_arrays.clear()
        super().close()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "episode_index" in options:
            self.episode_index = int(options["episode_index"])
        else:
            self.episode_index = int(self.np_random.integers(len(self.episodes)))
        self.ep = self.get_episode(self.episode_index)

        self.reference_budget = self.ep["budget"]
        self.budget = self.budget_scale * self.reference_budget
        self.cpa_target = self.ep["cpa"]
        if self.price_source == "competitor":
            self.price = self.ep["price"]
        else:
            self.price = self.ep["leastWinningCost"]

        # random numbers for conversions are drawn once per episode (same for every policy)
        n = len(self.ep["pValue"])
        self.value_noise = self.np_random.standard_normal(n).astype(np.float32)
        self.conversion_uniform = self.np_random.random(n).astype(np.float32)

        self.t = 0
        self.total_spend = 0.0
        self.total_conversions = 0.0
        self.total_expected_conversions = 0.0
        self.total_wins = 0
        self.total_opportunities = 0
        self.total_dropped = 0
        self.overspend = 0.0
        self.last = {"spend": 0.0, "conversions": 0.0, "expected_conversions": 0.0, "wins": 0,
                     "opportunities": 0, "price_ratio": 0.0, "coef": 0.0, "action": 0.0,
                     "overspend": 0.0}
        return self.get_obs(), self.get_info()

    def spend_cap(self):
        # most money an episode may spend in total
        if self.budget_mode == "hard":
            return self.budget
        return self.soft_spend_cap * self.budget

    def spend_limit(self):
        # money that may still be spent in this episode
        return self.spend_cap() - self.total_spend

    def tick_slice(self, t):
        start = int(self.ep["tick_start"][t])
        end = int(self.ep["tick_start"][t + 1])
        return start, end

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size != 1 or not np.isfinite(action[0]):
            raise ValueError("Action must be one finite number.")
        if self.t >= self.num_ticks:
            raise RuntimeError("Episode is finished. Call reset().")
        action = float(np.clip(action[0], -1.0, 1.0))
        coef = action_to_coef(action, self.max_bid_coef)

        start, end = self.tick_slice(self.t)
        p_value = self.ep["pValue"][start:end]
        # money in float64 (prices are stored as float32; float32 sums can pass the budget)
        price = self.price[start:end].astype(np.float64)
        cap = self.spend_cap()
        limit = cap - self.total_spend

        # bids for every opportunity of this tick
        if self.bid_type == "value":
            bids = coef * p_value * self.cpa_target
        else:
            bids = np.full(len(p_value), coef * self.flat_pvalue * self.cpa_target)
        if limit < self.min_remaining_budget:
            bids = np.zeros(len(p_value))

        won = (bids >= price) & (bids > 0)

        # episode spend after each accepted win; the same totals are compared with the cap and charged
        won_index = np.flatnonzero(won)
        totals = self.total_spend + np.cumsum(price[won_index])
        dropped = 0
        if len(totals) > 0 and totals[-1] > cap:
            # over-cost: randomly drop won opportunities until the tick fits the limit
            won_index = self.np_random.permutation(won_index)
            totals = self.total_spend + np.cumsum(price[won_index])
            keep = totals <= cap
            won[won_index[~keep]] = False
            dropped = int((~keep).sum())
            totals = totals[keep]
        new_total = float(totals[-1]) if len(totals) > 0 else self.total_spend

        # auction outcome
        step_spend = new_total - self.total_spend
        values = np.clip(p_value + self.ep["pValueSigma"][start:end] * self.value_noise[start:end], 0.0, 1.0)
        conversions = won & (self.conversion_uniform[start:end] < values)
        step_conversions = float(conversions.sum())
        step_expected = float(np.clip(p_value[won], 0.0, 1.0).sum())

        # trackers
        self.total_spend = new_total
        self.total_conversions += step_conversions
        self.total_expected_conversions += step_expected
        self.total_wins += int(won.sum())
        self.total_opportunities += len(p_value)
        self.total_dropped += dropped
        new_overspend = max(0.0, self.total_spend - self.budget)
        step_overspend = new_overspend - self.overspend
        self.overspend = new_overspend

        # observed market price of this tick (official history input); used only in the next observation
        lwc = self.ep["leastWinningCost"][start:end]
        mean_value = float(np.mean(p_value)) * self.cpa_target if len(p_value) > 0 else 0.0
        price_ratio = float(np.mean(lwc)) / mean_value if mean_value > 0 else 0.0
        self.last = {"spend": step_spend, "conversions": step_conversions, "expected_conversions": step_expected,
                     "wins": int(won.sum()), "opportunities": len(p_value), "price_ratio": price_ratio,
                     "coef": coef, "action": action, "overspend": step_overspend}
        self.t += 1

        terminated = self.t >= self.num_ticks or self.spend_limit() < self.min_remaining_budget
        truncated = False
        info = self.get_info()
        if self.reward_fn is None:
            reward = step_conversions
        else:
            reward = float(self.reward_fn(info, terminated))
        return self.get_obs(), reward, terminated, truncated, info

    def get_obs(self):
        ref = max(self.reference_budget, 1e-8)
        if self.t < self.num_ticks:
            start, end = self.tick_slice(self.t)
            current_value = float(self.ep["pValue"][start:end].sum()) * self.cpa_target / ref
            current_traffic = (end - start) / self.traffic_ref
        else:
            current_value = 0.0
            current_traffic = 0.0
        opportunities = self.last["opportunities"]
        win_rate = self.last["wins"] / opportunities if opportunities > 0 else 0.0
        remaining = self.budget - self.total_spend
        obs = np.array([
            (self.num_ticks - self.t) / self.num_ticks,
            remaining / max(self.budget, 1e-8),
            remaining / ref,
            self.last["spend"] / ref,
            self.last["conversions"] * self.cpa_target / ref,
            self.total_conversions * self.cpa_target / ref,
            current_value,
            current_traffic,
            self.last["price_ratio"],
            win_rate,
            self.last["action"],
        ], dtype=np.float32)
        obs = np.clip(obs, -OBS_LIMIT, OBS_LIMIT)
        return obs[self.obs_index]

    def get_info(self):
        conversions = self.total_conversions
        if conversions > 0:
            cpa = self.total_spend / conversions
            cpa_violation = cpa > self.cpa_target
        else:
            cpa = float("nan")
            cpa_violation = self.total_spend > 0
        return {
            "period": self.ep["period"],
            "advertiser": self.ep["advertiser"],
            "episode_index": self.episode_index,
            "time_step": self.t,
            "budget": self.budget,
            "reference_budget": self.reference_budget,
            "cpa_target": self.cpa_target,
            "step_spend": self.last["spend"],
            "step_conversions": self.last["conversions"],
            "step_expected_conversions": self.last["expected_conversions"],
            "step_wins": self.last["wins"],
            "step_coef": self.last["coef"],
            "step_overspend": self.last["overspend"],
            "total_spend": self.total_spend,
            "total_conversions": conversions,
            "total_expected_conversions": self.total_expected_conversions,
            "total_wins": self.total_wins,
            "total_opportunities": self.total_opportunities,
            "dropped_wins": self.total_dropped,
            "remaining_budget": self.budget - self.total_spend,
            "budget_utilization": self.total_spend / self.budget if self.budget > 0 else 0.0,
            "cpa": cpa,
            "cpa_violation": bool(cpa_violation),
            "overspend": self.overspend,
            "hard_budget_violation": bool(self.total_spend > self.budget),
            "score": official_score(conversions, self.total_spend, self.cpa_target),
        }


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(data, path):
    # write to a temporary file first so an interrupted write never leaves a broken file
    path = str(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(path + ".tmp", path)


def load_config(path="experiments/config.json"):
    return load_json(path)


def load_preprocessing_config(config):
    return load_json(os.path.join(config["data"]["processed_dir"], "preprocessing_config.json"))


def check_period(processed_dir, period, prep_fingerprint, num_ticks):
    # a period is complete only if its manifest matches the settings and every array is valid
    manifest_path = os.path.join(processed_dir, "manifests", "period_{}.json".format(period))
    if not os.path.exists(manifest_path):
        return ["missing manifest"]
    manifest = load_json(manifest_path)
    problems = []
    if manifest.get("prep_fingerprint") != prep_fingerprint:
        problems.append("preprocessing settings differ")
    if manifest.get("period") != period:
        problems.append("wrong period in manifest")
    try:
        arrays = load_period_arrays(os.path.join(processed_dir, manifest["period_dir"]))
    except Exception as error:
        return problems + ["unreadable arrays: " + str(error)]
    n_adv = manifest["n_advertisers"]
    n = manifest["n_opportunities"]
    for name in ["pValue", "pValueSigma", "price"]:
        if arrays[name].shape != (n_adv, n):
            problems.append(name + " has a wrong shape")
    if arrays["leastWinningCost"].shape != (n,):
        problems.append("leastWinningCost has a wrong shape")
    tick_start = np.asarray(arrays["tick_start"])
    if tick_start.shape != (num_ticks + 1,) or tick_start[0] != 0 or tick_start[-1] != n or np.any(np.diff(tick_start) < 0):
        problems.append("invalid tick_start")
    if len(manifest.get("campaigns", [])) != n_adv:
        problems.append("campaign list incomplete")
    return problems


def get_episodes(config, split):
    index = pd.read_csv(os.path.join(config["data"]["processed_dir"], "episodes_index.csv"))
    index = index[index["split"] == split].sort_values(["period", "advertiser"])
    episodes = index.to_dict("records")
    for episode in episodes:
        episode["period_dir"] = os.path.join(config["data"]["processed_dir"], episode["period_dir"])
    return episodes


def make_env(config, split, budget_level="medium", reward_fn=None, budget_mode="hard",
             use_budget_features=True, bid_type="value"):
    if not config["env"].get("action_bound_finalized", False):
        raise RuntimeError("max_bid_coef is not finalized (Khaled notebook, action bounds section).")
    prep = load_preprocessing_config(config)
    return AuctionEnv(
        episodes=get_episodes(config, split),
        budget_scale=config["env"]["budget_levels"][budget_level],
        budget_mode=budget_mode,
        reward_fn=reward_fn,
        use_budget_features=use_budget_features,
        bid_type=bid_type,
        max_bid_coef=config["env"]["max_bid_coef"],
        flat_pvalue=prep["flat_pvalue"],
        traffic_ref=prep["traffic_ref"],
        price_source=config["env"]["price_source"],
        soft_spend_cap=config["env"]["soft_spend_cap"],
        min_remaining_budget=config["env"]["min_remaining_budget"],
        num_ticks=config["data"]["num_ticks"],
        cache_size=config["env"]["cache_size"],
    )


SUMMARY_KEYS = ["period", "advertiser", "episode_index", "budget", "reference_budget", "cpa_target",
                "total_spend", "total_conversions", "total_expected_conversions", "total_wins",
                "budget_utilization", "cpa", "cpa_violation", "overspend", "hard_budget_violation",
                "score", "dropped_wins", "time_step"]


def run_episode(env, policy, episode_index, seed):
    # policy(obs, info) -> action in [-1, 1]
    obs, info = env.reset(seed=seed, options={"episode_index": episode_index})
    rows = []
    total_reward = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = policy(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        rows.append({"tick": info["time_step"] - 1, "coef": info["step_coef"], "step_spend": info["step_spend"],
                     "total_spend": info["total_spend"], "remaining_budget": info["remaining_budget"],
                     "step_conversions": info["step_conversions"], "step_wins": info["step_wins"],
                     "reward": reward})
    summary = {key: info[key] for key in SUMMARY_KEYS}
    summary["episode_reward"] = total_reward
    summary["last_tick"] = info["time_step"] - 1
    return summary, pd.DataFrame(rows)


def evaluate_policy_episodes(env, make_policy, episode_indices, base_seed=1000):
    # same seed per episode for every policy (common random numbers)
    summaries = []
    for episode_index in episode_indices:
        summary, _ = run_episode(env, make_policy(), episode_index, base_seed + int(episode_index))
        summaries.append(summary)
    return pd.DataFrame(summaries)


def select_episode_indices(n_episodes, max_episodes, seed=0):
    if max_episodes is None or max_episodes >= n_episodes:
        return list(range(n_episodes))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_episodes, size=max_episodes, replace=False).tolist())


def eval_episode_indices(config, split, n_episodes):
    # the same deterministic subset for baselines and RL
    limit = config["env"]["max_val_episodes"] if split == "val" else config["env"]["max_test_episodes"]
    return select_episode_indices(n_episodes, limit, config["env"]["episode_subset_seed"])
