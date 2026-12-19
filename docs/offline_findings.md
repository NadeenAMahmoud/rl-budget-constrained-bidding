# Offline RL Findings

## Status

No offline validation or test results are reported yet. A Khaled full-study processed handoff and run configuration are not present in the current workspace, so transition generation and real pilot/training runs are currently blocked. This document does not infer or interpolate missing results.

## Validation results

No completed validation run exists at this time. Final CQL hyperparameters remain provisional until the validation grid is executed.

## State-ablation observations

No state-ablation results exist yet. Comparisons will be restricted to medium-budget, shaped-reward runs and matched full-state models with seeds `0–2`.

## Limitations

- The final run matrix uses only 3 seeds, so seed-level variance and bootstrap-like uncertainty will have limited statistical power.
- The behavior policy and transition coverage may limit offline generalization.
- Offline validation is replay-environment performance and may differ from live AuctionNet conditions.
- CPA and conversion metrics depend on the shared sampled-conversion simulator.
- No held-out test split has been used or reported in this track.
