"""Reward functions for the AuctionNet bidding environment.

Every function has the signature reward(info, terminated) where info is the
dictionary returned by AuctionEnv.step. Rewards count simulated conversions
(each conversion is assumed to have the same value; no revenue or ROAS data exists).
All penalties are measured in conversions so they share the unit of the raw reward:
money / target CPA = conversions that money should buy at the target CPA.
The soft-budget reward must only be used with the soft-budget environment
(checked in online_rl/rl_utils.py).
"""

EPS = 1e-8


def reward_scale(info, normalize=True):
    if not normalize:
        return 1.0
    return max(info["reference_budget"] / max(info["cpa_target"], EPS), EPS)


def conversion_reward(info, use_expected=False):
    if use_expected:
        return info["step_expected_conversions"]
    return info["step_conversions"]


def underspend_penalty(info, target_utilization):
    utilization = info["total_spend"] / max(info["budget"], EPS)
    shortfall = max(0.0, target_utilization - utilization)
    return shortfall * info["budget"] / max(info["cpa_target"], EPS)


def cpa_penalty(info):
    allowed_spend = info["cpa_target"] * info["total_conversions"]
    excess = max(0.0, info["total_spend"] - allowed_spend)
    return excess / max(info["cpa_target"], EPS)


def overspend_penalty(info):
    return info["step_overspend"] / max(info["cpa_target"], EPS)


def raw_reward(info, terminated, normalize=True, use_expected=False):
    return conversion_reward(info, use_expected) / reward_scale(info, normalize)


def shaped_reward(info, terminated, target_utilization=0.8, underspend_coef=1.0, cpa_coef=1.0,
                  normalize=True, use_expected=False):
    reward = conversion_reward(info, use_expected)
    if terminated:
        reward -= underspend_coef * underspend_penalty(info, target_utilization)
        reward -= cpa_coef * cpa_penalty(info)
    return reward / reward_scale(info, normalize)


def soft_budget_reward(info, terminated, overspend_coef=2.0, normalize=True, use_expected=False):
    reward = conversion_reward(info, use_expected) - overspend_coef * overspend_penalty(info)
    return reward / reward_scale(info, normalize)


def make_reward_fn(name, params):
    normalize = params.get("normalize", True)
    use_expected = params.get("use_expected", False)
    if name == "raw":
        return lambda info, terminated: raw_reward(info, terminated, normalize, use_expected)
    if name == "shaped":
        return lambda info, terminated: shaped_reward(
            info, terminated, params["target_utilization"], params["underspend_coef"],
            params["cpa_coef"], normalize, use_expected)
    if name == "soft":
        return lambda info, terminated: soft_budget_reward(
            info, terminated, params["overspend_coef"], normalize, use_expected)
    raise ValueError("Unknown reward: " + name)
