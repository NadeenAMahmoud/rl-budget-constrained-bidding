"""Classical non-RL baselines: fixed bidding, value-proportional bidding, PID pacing.

All policies use the same interface as the RL agent: policy(obs, info) -> action in [-1, 1].
The action is a bid coefficient (see environment/auction_env.py):
- value-proportional: env bid_type="value", bid = coef * pValue * CPA
- fixed bidding:      env bid_type="flat",  bid = coef * flat_pvalue * CPA (same bid for every opportunity)
PID uses only info fields the RL agent also observes (time step, budget, spend so far) and the
training-period traffic schedule. The controller state is created per episode by make_pid_policy.
"""
import numpy as np

from environment.auction_env import coef_to_action


def make_constant_policy(coef, max_bid_coef):
    # one bid coefficient for the whole campaign
    action = np.array([coef_to_action(coef, max_bid_coef)], dtype=np.float32)

    def policy(obs, info):
        return action

    return policy


def make_pid_policy(base_coef, kp, ki, kd, spend_schedule, max_bid_coef, integral_limit=2.0):
    # spend_schedule[t] = target fraction of budget spent before tick t (length num_ticks + 1)
    state = {"integral": 0.0, "previous_error": 0.0}

    def policy(obs, info):
        t = info["time_step"]
        budget = max(info["budget"], 1e-8)
        target_spend = spend_schedule[t] * budget
        error = (target_spend - info["total_spend"]) / budget
        # anti-windup: clamp the integral
        state["integral"] = float(np.clip(state["integral"] + error, -integral_limit, integral_limit))
        derivative = error - state["previous_error"] if t > 0 else 0.0
        state["previous_error"] = error
        coef = base_coef + kp * error + ki * state["integral"] + kd * derivative
        coef = float(np.clip(coef, 0.0, max_bid_coef))
        return np.array([coef_to_action(coef, max_bid_coef)], dtype=np.float32)

    return policy


def uniform_grid(low, high, n_trials):
    return [float(x) for x in np.linspace(low, high, n_trials)]


def sample_pid_candidates(ranges, n_trials, seed):
    rng = np.random.default_rng(seed)
    candidates = []
    for _ in range(n_trials):
        candidates.append({name: float(rng.uniform(low, high)) for name, (low, high) in ranges.items()})
    return candidates
