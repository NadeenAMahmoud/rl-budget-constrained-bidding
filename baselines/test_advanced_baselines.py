"""Unit tests for the LP pacing and LinUCB AuctionEnv adapters."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.advanced_baselines import (
    load_bandit_checkpoint,
    make_frozen_linucb_policy,
    make_lp_pacing_policy,
    save_bandit_checkpoint,
    train_linucb_bandit,
)


class _DummyEnv:
    def __init__(self):
        self.max_bid_coef = 12.5
        self.budget_scale = 1.0
        self.price_source = "competitor"
        self.episodes = [{"budget": 100.0, "cpa": 10.0} for _ in range(3)]
        self._t = 0
        self._spend = 0.0

    def reset(self, seed=None, options=None):
        self._t = 0
        self._spend = 0.0
        obs = np.linspace(0.1, 1.0, 11, dtype=np.float32)
        info = {
            "time_step": 0,
            "budget": 100.0,
            "reference_budget": 100.0,
            "cpa_target": 10.0,
            "total_spend": 0.0,
            "total_conversions": 0.0,
            "step_conversions": 0.0,
            "step_expected_conversions": 0.0,
        }
        return obs, info

    def step(self, action):
        self._t += 1
        coef = (float(action[0]) + 1.0) / 2.0 * self.max_bid_coef
        spend = min(coef * 2.0, 100.0 - self._spend)
        self._spend += spend
        conv = 1.0 if 1.0 <= coef <= 3.0 else 0.1
        terminated = self._t >= 4
        obs = np.full(11, 1.0 - self._t / 4.0, dtype=np.float32)
        info = {
            "time_step": self._t,
            "budget": 100.0,
            "reference_budget": 100.0,
            "cpa_target": 10.0,
            "total_spend": self._spend,
            "total_conversions": conv * self._t,
            "step_conversions": conv,
            "step_expected_conversions": conv,
        }
        return obs, conv, terminated, False, info


class TestAdvancedBaselineAdapters(unittest.TestCase):
    def test_lp_adaptive_policy_reacts_to_overspend(self):
        schedule = np.linspace(0.0, 1.0, 5)
        pol = make_lp_pacing_policy(2.0, 12.5, schedule, mode="dual_adaptive", eta=2.0)
        a_on_track = pol(None, {"time_step": 1, "budget": 100.0, "total_spend": 25.0})
        a_overspent = pol(None, {"time_step": 2, "budget": 100.0, "total_spend": 95.0})
        self.assertEqual(a_on_track.shape, (1,))
        self.assertLess(float(a_overspent[0]), float(a_on_track[0]))

    def test_linucb_trains_persists_and_outputs_valid_action(self):
        env = _DummyEnv()
        bandit = train_linucb_bandit(env, actions=[0.5, 1.5, 3.0, 6.0], alpha=0.3, ridge=1.0, n_passes=2, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = save_bandit_checkpoint(bandit, Path(tmp) / "linucb.npz")
            loaded = load_bandit_checkpoint(ckpt)
        pol = make_frozen_linucb_policy(loaded, max_bid_coef=env.max_bid_coef)
        obs, info = env.reset(seed=1000, options={"episode_index": 0})
        act = pol(obs, info)
        self.assertEqual(act.shape, (1,))
        self.assertTrue(-1.0 <= float(act[0]) <= 1.0)


if __name__ == "__main__":
    unittest.main()
