"""Manual-calculation tests for online_rl/rewards.py. Run from the repository root:
python -m pytest online_rl/test_rewards.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from online_rl.rewards import (cpa_penalty, make_reward_fn, overspend_penalty, raw_reward, reward_scale,
                               shaped_reward, soft_budget_reward, underspend_penalty)


def make_info(**kwargs):
    info = {"reference_budget": 100.0, "budget": 100.0, "cpa_target": 10.0, "step_conversions": 0.0,
            "step_expected_conversions": 0.0, "total_spend": 0.0, "total_conversions": 0.0,
            "step_overspend": 0.0}
    info.update(kwargs)
    return info


def test_scale():
    assert reward_scale(make_info()) == 10.0
    assert reward_scale(make_info(), normalize=False) == 1.0


def test_raw_zero_and_positive():
    assert raw_reward(make_info(), False) == 0.0
    assert raw_reward(make_info(step_conversions=3.0), False) == 0.3
    assert raw_reward(make_info(step_conversions=3.0), False, normalize=False) == 3.0
    assert raw_reward(make_info(step_expected_conversions=0.5), False, normalize=False, use_expected=True) == 0.5


def test_underspend():
    assert underspend_penalty(make_info(total_spend=30.0), 0.8) == pytest.approx(5.0)
    assert underspend_penalty(make_info(total_spend=95.0), 0.8) == 0.0


def test_cpa_penalty():
    assert cpa_penalty(make_info(total_spend=80.0, total_conversions=5.0)) == pytest.approx(3.0)
    assert cpa_penalty(make_info(total_spend=40.0, total_conversions=5.0)) == 0.0
    assert cpa_penalty(make_info(total_spend=20.0)) == pytest.approx(2.0)


def test_shaped_only_at_end():
    info = make_info(step_conversions=1.0, total_spend=30.0, total_conversions=1.0)
    assert shaped_reward(info, False, normalize=False) == 1.0
    assert shaped_reward(info, True, normalize=False) == pytest.approx(-6.0)


def test_overspend():
    info = make_info(step_conversions=2.0, step_overspend=10.0)
    assert overspend_penalty(info) == 1.0
    assert soft_budget_reward(info, False, overspend_coef=2.0, normalize=False) == pytest.approx(0.0)


def test_zero_denominators():
    info = make_info(reference_budget=0.0, budget=0.0, cpa_target=0.0, total_spend=1.0, step_overspend=1.0)
    for value in [raw_reward(info, True), shaped_reward(info, True), soft_budget_reward(info, True),
                  underspend_penalty(info, 0.8), cpa_penalty(info), overspend_penalty(info)]:
        assert np.isfinite(value)


def test_make_reward_fn():
    params = {"normalize": False, "use_expected": False, "target_utilization": 0.8,
              "underspend_coef": 1.0, "cpa_coef": 1.0, "overspend_coef": 2.0}
    info = make_info(step_conversions=1.0, total_spend=30.0, total_conversions=1.0)
    assert make_reward_fn("raw", params)(info, True) == 1.0
    assert make_reward_fn("shaped", params)(info, True) == pytest.approx(-6.0)
    assert make_reward_fn("soft", params)(info, True) == 1.0
    with pytest.raises(ValueError):
        make_reward_fn("other", params)
