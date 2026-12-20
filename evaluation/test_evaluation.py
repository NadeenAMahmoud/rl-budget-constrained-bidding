"""Unit tests for evaluation/evaluation.py using synthetic fixtures."""

import unittest

import numpy as np
import pandas as pd

from evaluation.evaluation import (
    aggregate_seed_runs,
    bootstrap_ci,
    compare_methods_paired,
    interquartile_mean,
    summarize_episodes,
    summarize_failures,
    validate_episode_results,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_interquartile_mean_exact_cases(self) -> None:
        self.assertAlmostEqual(interquartile_mean([10.0, 20.0, 30.0, 40.0]), 25.0)
        # n=5: [1.25, 3.75] -> 0.75*2 + 1.0*3 + 0.75*4 = 7.5 / 2.5 = 3.0
        self.assertAlmostEqual(interquartile_mean([100.0, 1.0, 2.0, 3.0, 4.0]), 3.0)
        # Resistant to extreme outliers on both ends
        self.assertAlmostEqual(interquartile_mean([-1000.0, 10.0, 12.0, 10000.0]), 11.0)
        self.assertTrue(np.isnan(interquartile_mean([])))

    def test_bootstrap_ci_reproducible_and_bounded(self) -> None:
        data = [10.0, 12.0, 14.0, 16.0, 18.0]
        pt1, lo1, hi1 = bootstrap_ci(data, stat_fn=np.mean, n_resamples=2000, seed=123)
        pt2, lo2, hi2 = bootstrap_ci(data, stat_fn=np.mean, n_resamples=2000, seed=123)
        self.assertEqual((pt1, lo1, hi1), (pt2, lo2, hi2))
        self.assertAlmostEqual(pt1, 14.0)
        self.assertLessEqual(lo1, pt1)
        self.assertLessEqual(pt1, hi1)

    def test_validate_rejects_bad_inputs(self) -> None:
        good = pd.DataFrame(
            {
                "period": [16, 16],
                "advertiser": [0, 1],
                "budget": [1000.0, 2000.0],
                "total_spend": [900.0, 1500.0],
                "total_conversions": [10.0, 15.0],
                "budget_utilization": [0.9, 0.75],
                "hard_budget_violation": [False, False],
            }
        )
        diag = validate_episode_results(good)
        self.assertEqual(diag["rows"], 2)
        self.assertEqual(diag["hard_budget_violations"], 0)

        dup = pd.concat([good, good.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_episode_results(dup)

        neg = good.copy()
        neg.loc[0, "total_spend"] = -1.0
        with self.assertRaises(ValueError):
            validate_episode_results(neg)

    def test_summarize_episodes_and_seed_aggregation(self) -> None:
        rows = []
        for seed_idx, offset in enumerate([0.0, 1.0, 2.0, 3.0, 4.0]):
            for adv in range(4):
                rows.append(
                    {
                        "method": "online_rl",
                        "budget_level": "medium",
                        "reward_type": "raw",
                        "seed": seed_idx,
                        "period": 16,
                        "advertiser": adv,
                        "budget": 1000.0,
                        "total_spend": 900.0,
                        "total_conversions": 10.0 + offset + adv,
                        "budget_utilization": 0.9,
                        "hard_budget_violation": False,
                        "cpa_violation": False,
                        "score": 8.0 + offset,
                    }
                )
        df = pd.DataFrame(rows)
        summary = summarize_episodes(
            df,
            group_cols=("method", "budget_level", "reward_type"),
            n_resamples=500,
        )
        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(summary.loc[0, "total_conversions_mean"], 13.5)
        self.assertAlmostEqual(summary.loc[0, "aggregate_cpa"], 900.0 / 13.5)

        seed_agg = aggregate_seed_runs(df, n_resamples=500)
        self.assertEqual(seed_agg.loc[0, "n_seeds"], 5)
        self.assertAlmostEqual(seed_agg.loc[0, "total_conversions_mean"], 13.5)
        self.assertAlmostEqual(seed_agg.loc[0, "total_conversions_iqm"], 13.5)

    def test_compare_methods_paired(self) -> None:
        df_a = pd.DataFrame(
            {"period": [16, 16, 16, 16], "advertiser": [0, 1, 2, 3], "total_conversions": [12.0, 15.0, 9.0, 20.0]}
        )
        df_b = pd.DataFrame(
            {"period": [16, 16, 16, 16], "advertiser": [0, 1, 2, 3], "total_conversions": [10.0, 14.0, 9.0, 16.0]}
        )
        res = compare_methods_paired(df_a, df_b, n_resamples=500)
        self.assertEqual(res["n_episodes"], 4)
        self.assertEqual(res["a_wins"], 3)
        self.assertEqual(res["ties"], 1)
        self.assertEqual(res["b_wins"], 0)
        self.assertAlmostEqual(res["mean_diff"], 1.75)

        mismatch = df_b.iloc[:-1]
        with self.assertRaises(ValueError):
            compare_methods_paired(df_a, mismatch)

    def test_summarize_failures(self) -> None:
        df = pd.DataFrame(
            {
                "method": ["pid", "pid"],
                "budget_level": ["low", "low"],
                "period": [16, 16],
                "advertiser": [0, 1],
                "budget": [1000.0, 1000.0],
                "total_spend": [200.0, 1000.0],
                "total_conversions": [0.0, 12.0],
                "budget_utilization": [0.2, 1.0],
                "hard_budget_violation": [False, False],
                "cpa_violation": [False, True],
                "last_tick": [47, 15],
            }
        )
        failures = summarize_failures(df, num_ticks=48, low_utilization_threshold=0.5)
        self.assertEqual(failures.loc[0, "episodes"], 2)
        self.assertEqual(failures.loc[0, "hard_budget_violations"], 0)
        self.assertAlmostEqual(failures.loc[0, "under_utilization_rate"], 0.5)
        self.assertAlmostEqual(failures.loc[0, "zero_conversion_rate"], 0.5)
        self.assertAlmostEqual(failures.loc[0, "cpa_violation_rate"], 0.5)
        self.assertAlmostEqual(failures.loc[0, "early_exhaustion_rate"], 0.5)

    def test_fractional_cpa_violation_rate_uses_float_mean(self) -> None:
        df = pd.DataFrame(
            [
                {"period": 16, "advertiser": 0, "budget": 100.0, "total_spend": 90.0,
                 "total_conversions": 10.0, "budget_utilization": 0.9,
                 "hard_budget_violation": False, "cpa_violation": 0.0},
                {"period": 16, "advertiser": 1, "budget": 100.0, "total_spend": 95.0,
                 "total_conversions": 9.0, "budget_utilization": 0.95,
                 "hard_budget_violation": False, "cpa_violation": 1.0 / 3.0},
                {"period": 16, "advertiser": 2, "budget": 100.0, "total_spend": 100.0,
                 "total_conversions": 8.0, "budget_utilization": 1.0,
                 "hard_budget_violation": False, "cpa_violation": 2.0 / 3.0},
            ]
        )
        summary = summarize_episodes(df, n_resamples=200, seed=0)
        self.assertAlmostEqual(float(summary["cpa_violation_rate"].iloc[0]), 1.0 / 3.0, places=9)


if __name__ == "__main__":
    unittest.main()
