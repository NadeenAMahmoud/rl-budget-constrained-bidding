import unittest
import pandas as pd
from experiments.result_schema import validate_results, add_derived_metrics, aggregate_roas

class TestResultSchema(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([{
            "method":"lp_pacing", "run_id":"r1", "split":"val", "budget_level":"low",
            "reward_type":"not_applicable", "seed":1, "period":13, "advertiser":42,
            "budget":100.0, "total_spend":50.0, "total_conversions":5,
            "budget_utilization":0.5, "hard_budget_violation":0,
            "total_conversion_value":125.0
        }])

    def test_valid(self):
        self.assertEqual(validate_results(self.df)["rows"], 1)

    def test_roas_uses_actual_value(self):
        out = add_derived_metrics(self.df)
        self.assertAlmostEqual(out.roas.iloc[0], 2.5)
        self.assertAlmostEqual(aggregate_roas(self.df), 2.5)

    def test_missing_conversion_value_is_not_invented(self):
        df = self.df.drop(columns="total_conversion_value")
        self.assertTrue(add_derived_metrics(df).roas.isna().all())
        self.assertTrue(pd.isna(aggregate_roas(df)))

    def test_duplicate_episode_rejected(self):
        df = pd.concat([self.df, self.df], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_results(df)

if __name__ == '__main__':
    unittest.main()
