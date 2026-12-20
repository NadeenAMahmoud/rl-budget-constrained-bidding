# Offline RL Findings

## Status

The 21-run deadline matrix completed: 18 main runs and 3 medium-budget/shaped-reward state-ablation runs. All 21 run identities are present with status `done`, 21 model checkpoints, 21 training-curves CSVs, and 21 validation episode CSVs. No held-out test split was used.

## Validation tuning

The 12-candidate medium-budget grid completed on seed 0 with 50,000 CQL steps. The highest mean validation conversions were 27.020833 for conservative weight `10.0` and actor learning rate `0.0001` on the raw-reward run. Every tuning candidate reported zero hard-budget violations. The frozen hyperparameters are batch size `256`, gamma `0.99`, actor learning rate `0.0001`, critic learning rate `0.0003`, conservative weight `10.0`, 10 action samples, 2 critics, and tau `0.005`.

## Deadline matrix results

The completed 21-run matrix used 5,000 CQL steps per run on CUDA. This is a shorter-horizon deadline experiment, not evidence equivalent to a full 200,000-step training protocol.

| Budget | Reward | Mean validation conversions across 3 seeds |
|---|---|---:|
| Low | Raw | 14.4479 |
| Low | Shaped | 14.4965 |
| Medium | Raw | 25.8542 |
| Medium | Shaped | 25.5521 |
| High | Raw | 37.7917 |
| High | Shaped | 37.9028 |

## State-ablation observation

For medium budget and shaped reward, mean validation conversions were 25.5521 for the full-state 3-seed comparison and 25.3889 for the no-budget-feature 3-seed models. The no-budget-feature mean was 0.1632 conversions lower, but the difference is small and should not be interpreted as statistically definitive.

## Limitations

- The final deadline matrix used 5,000 CQL steps per run instead of a longer 200,000-step protocol.
- The final run matrix uses only 3 seeds, so seed-level variance and statistical power are limited.
- The behavior policy and transition coverage may limit offline generalization.
- Offline validation is replay-environment performance and may differ from live AuctionNet conditions.
- CPA and conversion metrics depend on the shared sampled-conversion simulator.
- No held-out test split was used or reported in this track.
