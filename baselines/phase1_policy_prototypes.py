"""Environment-agnostic Phase 1 prototypes for advanced bidding baselines.

These classes are deliberately decoupled from AuctionNet/Gymnasium. They are
not yet integrated or validated against Khaled's environment. The caller must
supply opportunity arrays or observations/rewards using the eventual shared API.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class LPDualPacing:
    """Calibrate a single shadow price on training opportunities only.

    Given value v_j and payment/clearing-price p_j, choose opportunities where
    v_j - lambda*p_j > 0. The returned alpha=1/lambda is a multiplier in the
    equivalent value-per-price threshold. This is a simple fractional-knapsack
    dual calibration, not a full environment-specific bid policy.
    """
    alpha: float = 1.0
    fitted_lambda: float = 1.0
    target_spend_fraction: float = 1.0

    def fit(self, values, prices, budget: float, *, iterations: int = 100):
        v = np.asarray(values, dtype=float)
        p = np.asarray(prices, dtype=float)
        if v.ndim != 1 or p.ndim != 1 or len(v) != len(p) or len(v) == 0:
            raise ValueError("values and prices must be non-empty 1D arrays of equal length")
        if not np.isfinite(v).all() or not np.isfinite(p).all():
            raise ValueError("values and prices must be finite")
        if (v < 0).any() or (p < 0).any() or budget <= 0:
            raise ValueError("values/prices must be non-negative and budget positive")
        positive = p > 0
        ratios = v[positive] / p[positive]
        if len(ratios) == 0 or not (v > 0).any():
            self.fitted_lambda, self.alpha = float("inf"), 0.0
            return self
        lo, hi = 0.0, max(float(ratios.max()), 1.0)
        # Find lambda so the selected training spend is near the target budget.
        for _ in range(iterations):
            mid = (lo + hi) / 2.0
            spend = float(p[(v - mid * p) > 0].sum())
            if spend > budget:
                lo = mid
            else:
                hi = mid
        self.fitted_lambda = hi
        self.alpha = (1.0 / hi) if hi > 0 else float("inf")
        return self

    def bid_multiplier(self, *, clip=(0.0, 15.0)) -> float:
        return float(np.clip(self.alpha, clip[0], clip[1]))


class LinUCBContextualBandit:
    """Disjoint LinUCB over a finite grid of bid multipliers.

    `select(context)` returns an index into `actions`; after the environment
    reveals the immediate reward, call `update(context, action_index, reward)`.
    No next-state value is used (one-step contextual bandit, gamma=0).
    """
    def __init__(self, actions, *, alpha: float = 0.5, ridge: float = 1.0):
        self.actions = np.asarray(actions, dtype=float)
        if self.actions.ndim != 1 or len(self.actions) < 2:
            raise ValueError("actions must be a 1D array with at least two values")
        if not np.isfinite(self.actions).all() or (self.actions < 0).any():
            raise ValueError("actions must be finite and non-negative")
        if alpha < 0 or ridge <= 0:
            raise ValueError("alpha must be non-negative and ridge positive")
        self.alpha, self.ridge = float(alpha), float(ridge)
        self.A = None
        self.b = None

    def _x(self, context):
        x = np.asarray(context, dtype=float).reshape(-1)
        if x.size == 0 or not np.isfinite(x).all():
            raise ValueError("context must be a non-empty finite vector")
        if self.A is None:
            d = len(x)
            self.A = np.repeat((self.ridge * np.eye(d))[None, :, :], len(self.actions), axis=0)
            self.b = np.zeros((len(self.actions), d), dtype=float)
        if len(x) != self.A.shape[1]:
            raise ValueError("context dimension changed after initialization")
        return x

    def select(self, context) -> int:
        x = self._x(context)
        scores = np.empty(len(self.actions), dtype=float)
        for a in range(len(self.actions)):
            inv = np.linalg.inv(self.A[a])
            theta = inv @ self.b[a]
            scores[a] = float(theta @ x + self.alpha * np.sqrt(max(x @ inv @ x, 0.0)))
        return int(np.argmax(scores))

    def update(self, context, action_index: int, reward: float):
        x = self._x(context)
        if not 0 <= int(action_index) < len(self.actions):
            raise IndexError("action_index out of range")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        a = int(action_index)
        self.A[a] += np.outer(x, x)
        self.b[a] += float(reward) * x

    def action_value(self, action_index: int) -> float:
        return float(self.actions[int(action_index)])
