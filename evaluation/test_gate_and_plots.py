"""Unit tests for the revised-matrix test gate and plotting utilities."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evaluation.plots import (
    plot_cpa_vs_conversions,
    plot_metric_by_budget,
    plot_state_ablation,
    plot_utilization_and_violations,
)
from evaluation.test_gate import evaluate_test_gate, expected_rl_run_specs
from experiments.result_schema import (
    NON_RL_METHODS,
    REVISED_EXPECTED_DATA_FINGERPRINT,
    REVISED_EXPECTED_ENV_VERSION,
)


def _complete_rl_runs():
    runs = []
    for method in ("online_rl", "offline_rl"):
        for m, b, r, sv, seed in expected_rl_run_specs(method):
            runs.append(
                {
                    "run_id": f"{m}_{b}_{r}_{sv}_seed{seed}",
                    "method": m,
                    "budget_level": b,
                    "reward_type": r,
                    "state_variant": sv,
                    "seed": seed,
                    "status": "finished",
                    "hard_budget_violations": 0,
                }
            )
    return runs


class TestRevisedGate(unittest.TestCase):
    def test_expected_counts_are_21_per_rl_method(self):
        online = expected_rl_run_specs("online_rl")
        offline = expected_rl_run_specs("offline_rl")
        self.assertEqual(len(online), 21)
        self.assertEqual(len(offline), 21)
        self.assertEqual(sum(1 for s in online if s[3] == "full"), 18)
        self.assertEqual(sum(1 for s in online if s[3] == "no_budget"), 3)

    def test_gate_opens_only_when_all_prerequisites_met(self):
        res = evaluate_test_gate(
            _complete_rl_runs(),
            NON_RL_METHODS,
            env_version=REVISED_EXPECTED_ENV_VERSION,
            data_fingerprint=REVISED_EXPECTED_DATA_FINGERPRINT,
            mentor_confirmed_three_seeds=True,
        )
        self.assertTrue(res["gate_open"])
        self.assertEqual(res["blockers"], [])

    def test_gate_blocks_without_mentor_confirmation_or_missing_runs(self):
        partial = _complete_rl_runs()[:-1]
        res = evaluate_test_gate(
            partial,
            sorted(NON_RL_METHODS)[:3],
            env_version="2026-12-01",
            data_fingerprint="wrong",
            mentor_confirmed_three_seeds=False,
        )
        self.assertFalse(res["gate_open"])
        self.assertGreaterEqual(len(res["blockers"]), 5)

    def test_gate_blocks_hard_budget_violation(self):
        runs = _complete_rl_runs()
        runs[0]["hard_budget_violations"] = 1
        res = evaluate_test_gate(
            runs,
            NON_RL_METHODS,
            env_version=REVISED_EXPECTED_ENV_VERSION,
            data_fingerprint=REVISED_EXPECTED_DATA_FINGERPRINT,
            mentor_confirmed_three_seeds=True,
        )
        self.assertFalse(res["gate_open"])
        self.assertTrue(any("Hard budget" in b for b in res["blockers"]))


class TestPlots(unittest.TestCase):
    def test_plots_write_png_files(self):
        summary = pd.DataFrame(
            [
                {
                    "method": "fixed",
                    "budget_level": "medium",
                    "total_conversions_iqm": 10.0,
                    "total_conversions_iqm_ci_low": 9.0,
                    "total_conversions_iqm_ci_high": 11.0,
                    "total_conversions_mean": 10.2,
                    "aggregate_cpa": 120.0,
                    "budget_utilization_mean": 0.9,
                    "cpa_violation_rate": 0.7,
                },
                {
                    "method": "lp_pacing",
                    "budget_level": "medium",
                    "total_conversions_iqm": 20.0,
                    "total_conversions_iqm_ci_low": 18.0,
                    "total_conversions_iqm_ci_high": 22.0,
                    "total_conversions_mean": 20.1,
                    "aggregate_cpa": 95.0,
                    "budget_utilization_mean": 0.96,
                    "cpa_violation_rate": 0.45,
                },
            ]
        )
        ablation = pd.DataFrame(
            [
                {"method": "online_rl", "state_variant": "full", "total_conversions_mean": 31.7, "total_conversions_std": 0.5},
                {"method": "online_rl", "state_variant": "no_budget", "total_conversions_mean": 28.1, "total_conversions_std": 1.1},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = plot_metric_by_budget(summary, output_path=Path(tmp) / "m.png")
            p2 = plot_cpa_vs_conversions(summary, output_path=Path(tmp) / "c.png")
            p3 = plot_utilization_and_violations(summary, output_path=Path(tmp) / "u.png")
            p4 = plot_state_ablation(ablation, output_path=Path(tmp) / "a.png")
            for p in (p1, p2, p3, p4):
                self.assertTrue(p.exists() and p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
