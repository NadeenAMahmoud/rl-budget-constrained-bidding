import unittest
import numpy as np
from baselines.phase1_policy_prototypes import LPDualPacing, LinUCBContextualBandit

class TestLPDualPacing(unittest.TestCase):
    def test_fit_returns_bounded_multiplier(self):
        p = LPDualPacing().fit([10, 8, 2, 1], [2, 2, 2, 2], budget=4)
        self.assertGreaterEqual(p.bid_multiplier(), 0)
        self.assertLessEqual(p.bid_multiplier(), 15)

    def test_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            LPDualPacing().fit([1], [1], budget=0)

class TestLinUCB(unittest.TestCase):
    def test_select_and_update(self):
        bandit = LinUCBContextualBandit([0.5, 1.0, 2.0], alpha=0.2)
        x = np.array([1.0, 0.25, 0.75])
        action = bandit.select(x)
        bandit.update(x, action, 1.0)
        self.assertIn(bandit.select(x), range(3))
        self.assertEqual(bandit.action_value(1), 1.0)

    def test_rejects_dimension_change(self):
        bandit = LinUCBContextualBandit([0.5, 1.0])
        bandit.select([1, 2])
        with self.assertRaises(ValueError):
            bandit.select([1, 2, 3])

if __name__ == '__main__':
    unittest.main()
