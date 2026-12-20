# Phase 1 test instructions

From the repository root, run:

```bash
python -m unittest evaluation.test_evaluation baselines.test_phase1_policy_prototypes experiments.test_result_schema -v
```

The Phase 1 additions were tested with 14 passing unit tests in the current Python environment. These tests cover the evaluation utilities, schema validation/derived metrics, and environment-agnostic LP/LinUCB prototypes. They do not validate AuctionNet integration or benchmark performance.
