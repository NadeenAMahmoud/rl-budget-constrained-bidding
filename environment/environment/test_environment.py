"""Tests for environment/auction_env.py. Run from the project root:
python -m pytest environment/test_environment.py -q -p no:cacheprovider
Synthetic periods below are test fixtures only.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.auction_env import (AuctionEnv, action_to_coef, check_period, coef_to_action, load_json,
                                     official_score, run_episode, save_json)


def write_period(folder, ticks, budgets, cpas, period=1, lwc=None):
    # one advertiser row per budget; every advertiser sees the same opportunities
    os.makedirs(folder, exist_ok=True)
    p_value = np.concatenate([t["pValue"] for t in ticks]).astype(np.float32)
    sigma = np.concatenate([t["sigma"] for t in ticks]).astype(np.float32)
    price = np.concatenate([t["price"] for t in ticks]).astype(np.float32)
    n_adv = len(budgets)
    np.save(os.path.join(folder, "pValue.npy"), np.tile(p_value, (n_adv, 1)))
    np.save(os.path.join(folder, "pValueSigma.npy"), np.tile(sigma, (n_adv, 1)))
    np.save(os.path.join(folder, "price.npy"), np.tile(price, (n_adv, 1)))
    np.save(os.path.join(folder, "leastWinningCost.npy"), price if lwc is None else lwc.astype(np.float32))
    tick_start = np.concatenate([[0], np.cumsum([len(t["pValue"]) for t in ticks])]).astype(np.int64)
    np.save(os.path.join(folder, "tick_start.npy"), tick_start)
    return [{"period_dir": str(folder), "row": i, "period": period, "advertiser": i,
             "budget": budgets[i], "cpa": cpas[i]} for i in range(n_adv)]


def manual_ticks():
    return [
        {"pValue": np.array([1.0, 0.25]), "sigma": np.zeros(2), "price": np.array([3.0, 2.0])},
        {"pValue": np.array([1.0, 1.0, 1.0]), "sigma": np.zeros(3), "price": np.array([2.0, 2.0, 2.0])},
    ]


@pytest.fixture
def manual_episodes(tmp_path):
    return write_period(tmp_path / "manual", manual_ticks(), budgets=[5.0], cpas=[4.0])


@pytest.fixture
def random_episodes(tmp_path):
    rng = np.random.default_rng(0)
    ticks = []
    for _ in range(48):
        n = int(rng.integers(20, 60))
        p_value = rng.uniform(0.0, 0.05, n)
        ticks.append({"pValue": p_value, "sigma": 0.2 * p_value, "price": rng.uniform(0.01, 0.3, n)})
    return write_period(tmp_path / "random", ticks, budgets=[10.0, 10.0, 10.0], cpas=[5.0, 5.0, 5.0])


def make_manual_env(manual_episodes, **kwargs):
    params = {"num_ticks": 2, "max_bid_coef": 2.0, "traffic_ref": 2.0}
    params.update(kwargs)
    return AuctionEnv(manual_episodes, **params)


def test_action_mapping():
    assert action_to_coef(-1.0, 3.0) == 0.0
    assert action_to_coef(1.0, 3.0) == 3.0
    assert abs(coef_to_action(1.5, 3.0)) < 1e-12
    assert coef_to_action(10.0, 3.0) == 1.0


def test_official_score():
    assert official_score(0, 10.0, 2.0) == 0.0
    assert official_score(10, 10.0, 2.0) == 10.0
    # cpa 4 > target 2 -> penalty (2/4)^2 = 0.25
    assert abs(official_score(10, 40.0, 2.0) - 2.5) < 1e-6


def test_reset_observation(manual_episodes):
    env = make_manual_env(manual_episodes)
    obs, info = env.reset(seed=0)
    expected = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert obs.shape == (11,)
    assert np.allclose(obs, expected, atol=1e-6)
    assert env.observation_space.contains(obs)
    assert info["time_step"] == 0 and info["total_spend"] == 0.0


def test_manual_episode(manual_episodes):
    env = make_manual_env(manual_episodes)
    env.reset(seed=0)
    action = np.array([coef_to_action(1.0, 2.0)], dtype=np.float32)

    # tick 0: bids [4, 1], prices [3, 2] -> win first opportunity, pay 3, 1 conversion
    obs, reward, terminated, truncated, info = env.step(action)
    assert info["step_spend"] == 3.0
    assert info["step_wins"] == 1
    assert info["step_conversions"] == 1.0
    assert reward == 1.0
    assert not terminated and not truncated
    expected = [0.5, 0.4, 0.4, 0.6, 0.8, 0.8, 2.4, 1.5, 1.0, 0.5, 0.0]
    assert np.allclose(obs, expected, atol=1e-6)

    # tick 1: three wins cost 6 > remaining 2 -> only one kept
    obs, reward, terminated, truncated, info = env.step(action)
    assert info["step_spend"] == 2.0
    assert info["dropped_wins"] == 2
    assert info["total_spend"] == 5.0
    assert info["total_conversions"] == 2.0
    assert info["budget_utilization"] == 1.0
    assert info["cpa"] == 2.5
    assert not info["cpa_violation"]
    assert info["score"] == 2.0
    assert not info["hard_budget_violation"]
    assert terminated and not truncated


def test_budget_scale(manual_episodes):
    env = make_manual_env(manual_episodes, budget_scale=2.0)
    env.reset(seed=0)
    action = np.array([0.0], dtype=np.float32)
    env.step(action)
    _, _, terminated, _, info = env.step(action)
    assert info["budget"] == 10.0
    assert info["total_spend"] == 9.0
    assert info["total_conversions"] == 4.0
    assert terminated


def test_flat_bidding_differs(manual_episodes):
    env = make_manual_env(manual_episodes, bid_type="flat", flat_pvalue=0.5)
    env.reset(seed=0)
    # flat bid = 1 * 0.5 * 4 = 2 for every opportunity -> wins only the second one (price 2)
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    assert info["step_wins"] == 1
    assert info["step_spend"] == 2.0
    assert abs(info["step_expected_conversions"] - 0.25) < 1e-6


def test_official_lwc_price(tmp_path):
    # competitor price 3 and 2, logged leastWinningCost 1 and 1
    episodes = write_period(tmp_path / "lwc", manual_ticks(), budgets=[50.0], cpas=[4.0],
                            lwc=np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
    env = AuctionEnv(episodes, num_ticks=2, max_bid_coef=2.0, price_source="official_lwc")
    env.reset(seed=0)
    # bids [4, 1] >= 1 -> both won, each pays 1
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    assert info["step_wins"] == 2
    assert info["step_spend"] == 2.0


def test_hard_budget_never_exceeded(random_episodes):
    env = AuctionEnv(random_episodes, max_bid_coef=50.0)
    for seed in range(5):
        env.reset(seed=seed)
        terminated = False
        while not terminated:
            _, reward, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
            assert info["total_spend"] <= info["budget"] + 1e-6
            assert info["step_spend"] >= 0.0
            assert info["overspend"] == 0.0
            assert np.isfinite(reward)
        assert not info["hard_budget_violation"]


def test_fractional_prices_near_budget(tmp_path):
    # regression: float32 sums of fractional prices once charged 0.00047 above a 4800 budget
    rng = np.random.default_rng(1)
    prices = rng.uniform(0.01, 0.3, 20000).astype(np.float32)
    ticks = [{"pValue": np.ones(10000), "sigma": np.zeros(10000), "price": prices[:10000]},
             {"pValue": np.ones(10000), "sigma": np.zeros(10000), "price": prices[10000:]}]
    float32_totals = np.cumsum(prices)
    budgets = [float(float32_totals[k]) for k in [2999, 7777, 12345, 15000]] + [4800.0, 1000.1]
    folder = tmp_path / "fractional"
    for mode in ["hard", "soft"]:
        episodes = write_period(folder, ticks, budgets=budgets, cpas=[1.0] * len(budgets))
        env = AuctionEnv(episodes, num_ticks=2, max_bid_coef=2.0, budget_mode=mode, soft_spend_cap=1.5)
        for i in range(len(budgets)):
            env.reset(seed=i, options={"episode_index": i})
            terminated = False
            spends = []
            while not terminated:
                _, _, terminated, _, info = env.step(np.array([1.0], dtype=np.float32))
                spends.append(info["step_spend"])
                assert info["step_spend"] >= 0.0
            if mode == "hard":
                assert info["total_spend"] <= info["budget"]
                assert not info["hard_budget_violation"]
                assert info["overspend"] == 0.0
            else:
                assert info["total_spend"] <= 1.5 * info["budget"]
                assert info["overspend"] == max(0.0, info["total_spend"] - info["budget"])
            assert abs(sum(spends) - info["total_spend"]) < 1e-6


def test_soft_budget_overspend(manual_episodes):
    env = make_manual_env(manual_episodes, budget_mode="soft", soft_spend_cap=1.5)
    env.reset(seed=0)
    action = np.array([0.0], dtype=np.float32)
    env.step(action)
    _, _, terminated, _, info = env.step(action)
    # limit 7.5: after spend 3, room 4.5 -> two wins of 2 kept
    assert info["total_spend"] == 7.0
    assert info["overspend"] == 2.0
    assert info["step_overspend"] == 2.0
    assert info["total_spend"] <= 1.5 * info["budget"]
    assert info["hard_budget_violation"]
    assert terminated


def test_zero_budget(tmp_path):
    episodes = write_period(tmp_path / "zero", manual_ticks(), budgets=[0.0], cpas=[4.0])
    env = AuctionEnv(episodes, num_ticks=2, max_bid_coef=2.0)
    obs, _ = env.reset(seed=0)
    assert np.all(np.isfinite(obs))
    _, reward, terminated, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["total_spend"] == 0.0
    assert reward == 0.0
    assert terminated


def test_zero_conversions(tmp_path):
    ticks = [{"pValue": np.zeros(3), "sigma": np.zeros(3), "price": np.ones(3)}] * 2
    episodes = write_period(tmp_path / "noconv", ticks, budgets=[5.0], cpas=[4.0])
    env = AuctionEnv(episodes, num_ticks=2, max_bid_coef=2.0)
    env.reset(seed=0)
    for _ in range(2):
        _, _, terminated, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["total_conversions"] == 0.0
    assert info["total_spend"] == 0.0
    assert np.isnan(info["cpa"])
    assert not info["cpa_violation"]
    assert info["score"] == 0.0
    assert terminated


def test_invalid_actions(manual_episodes):
    env = make_manual_env(manual_episodes)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    # out of range is clipped to the maximum coefficient
    _, _, _, _, info = env.step(np.array([5.0], dtype=np.float32))
    assert info["step_coef"] == 2.0


def test_invalid_settings(manual_episodes):
    with pytest.raises(ValueError):
        AuctionEnv(manual_episodes, max_bid_coef=float("inf"))
    with pytest.raises(ValueError):
        AuctionEnv(manual_episodes, budget_mode="other")
    with pytest.raises(ValueError):
        AuctionEnv([], max_bid_coef=1.0)


def test_step_after_end_raises(manual_episodes):
    env = make_manual_env(manual_episodes, budget_scale=100.0)
    env.reset(seed=0)
    env.step(np.array([0.0], dtype=np.float32))
    env.step(np.array([0.0], dtype=np.float32))
    with pytest.raises(RuntimeError):
        env.step(np.array([0.0], dtype=np.float32))


def test_episode_length_and_truncation(random_episodes):
    env = AuctionEnv(random_episodes, max_bid_coef=0.01)
    env.reset(seed=0)
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(np.array([-1.0], dtype=np.float32))
        steps += 1
        assert not truncated
    assert steps == 48


def test_reduced_state(random_episodes):
    env = AuctionEnv(random_episodes, use_budget_features=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    assert "budget_left_ratio" not in env.obs_names
    obs, _, _, _, _ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


def test_seed_reproducibility(random_episodes):
    results = []
    for _ in range(2):
        env = AuctionEnv(random_episodes)
        env.reset(seed=42)
        rng = np.random.default_rng(7)
        infos = []
        terminated = False
        while not terminated:
            action = rng.uniform(-1, 1, 1).astype(np.float32)
            _, _, terminated, _, info = env.step(action)
            infos.append((info["total_spend"], info["total_conversions"], info["episode_index"]))
        results.append(infos)
    assert results[0] == results[1]


def test_bounded_cache(random_episodes):
    env = AuctionEnv(random_episodes, cache_size=1)
    for i in range(3):
        env.reset(seed=i, options={"episode_index": i})
    assert len(env.cache) == 1
    assert list(env.cache) == [2]
    no_cache = AuctionEnv(random_episodes, cache_size=0)
    no_cache.reset(seed=0)
    assert len(no_cache.cache) == 0
    env.close()
    assert len(env.cache) == 0 and len(env.period_arrays) == 0


def test_cache_does_not_change_results(random_episodes):
    policy = lambda obs, info: np.array([0.0], dtype=np.float32)
    cached, _ = run_episode(AuctionEnv(random_episodes, cache_size=8), policy, 1, 3)
    uncached, _ = run_episode(AuctionEnv(random_episodes, cache_size=0), policy, 1, 3)
    for key in ["total_spend", "total_conversions", "total_wins", "time_step"]:
        assert cached[key] == uncached[key]


def test_metrics_consistent(random_episodes):
    env = AuctionEnv(random_episodes)
    policy = lambda obs, info: np.array([0.0], dtype=np.float32)
    summary, trajectory = run_episode(env, policy, episode_index=1, seed=3)
    assert abs(trajectory["step_spend"].sum() - summary["total_spend"]) < 1e-6
    assert abs(trajectory["step_conversions"].sum() - summary["total_conversions"]) < 1e-6
    assert abs(trajectory["reward"].sum() - summary["episode_reward"]) < 1e-6
    assert abs(summary["budget_utilization"] - summary["total_spend"] / summary["budget"]) < 1e-9
    assert summary["advertiser"] == 1


def test_reward_fn_is_used(manual_episodes):
    env = make_manual_env(manual_episodes, reward_fn=lambda info, terminated: info["step_spend"] + (10 if terminated else 0))
    env.reset(seed=0)
    _, reward, _, _, _ = env.step(np.array([0.0], dtype=np.float32))
    assert reward == 3.0
    _, reward, _, _, _ = env.step(np.array([0.0], dtype=np.float32))
    assert reward == 12.0


def test_check_period(tmp_path):
    processed = tmp_path / "processed"
    episodes = write_period(processed / "periods" / "period_1", manual_ticks(), budgets=[5.0], cpas=[4.0])
    manifest = {"period": 1, "prep_fingerprint": "abc", "period_dir": "periods/period_1", "n_advertisers": 1,
                "n_opportunities": 5, "campaigns": episodes}
    assert check_period(str(processed), 1, "abc", 2) == ["missing manifest"]
    save_json(manifest, str(processed / "manifests" / "period_1.json"))
    assert check_period(str(processed), 1, "abc", 2) == []
    assert "preprocessing settings differ" in check_period(str(processed), 1, "other", 2)
    assert "invalid tick_start" in check_period(str(processed), 1, "abc", 3)


def test_save_json_accepts_path(tmp_path):
    # pathlib.Path and str give the same file; no temporary file is left behind
    save_json({"a": 1}, tmp_path / "sub" / "x.json")
    save_json({"a": 2}, str(tmp_path / "sub" / "y.json"))
    assert load_json(tmp_path / "sub" / "x.json") == {"a": 1}
    assert load_json(str(tmp_path / "sub" / "y.json")) == {"a": 2}
    assert not (tmp_path / "sub" / "x.json.tmp").exists()


def test_gymnasium_checker(random_episodes):
    from gymnasium.utils.env_checker import check_env
    check_env(AuctionEnv(random_episodes), skip_render_check=True)


def test_sb3_checker(random_episodes):
    from stable_baselines3.common.env_checker import check_env
    check_env(AuctionEnv(random_episodes), warn=True)
