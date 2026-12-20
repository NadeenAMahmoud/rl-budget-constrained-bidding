# Offline RL Findings

## Status

The Khaled full-study processed handoff is available locally. The 12 required budget/reward/state transition NPZ variants were generated from 288 training episodes. No held-out test split is used by offline tuning or pilot evaluation.

## Pilot

A medium-budget, raw-reward, full-state CQL pilot completed 5,000 steps in 93.38 seconds on seed 0. It saved a 2.9 MB checkpoint and training-curves CSV. Validation over 96 episodes produced:

- Mean total conversions: 25.59375
- Mean total spend: 1850.9558348999515
- Mean budget utilization: 0.6740882303646063
- Hard-budget violations: 0

The pilot loss output was finite and training completed without a crash; more steps are required before the loss curve is used for tuning conclusions.

## Validation tuning

The 12-candidate medium-budget grid completed with seed 0 on 50,000 CQL steps. The highest mean validation conversions were 27.020833 for conservative weight `10.0` and actor learning rate `0.0001` on the raw-reward run. Every tuning candidate reported zero hard-budget violations. The frozen hyperparameters are batch size `256`, gamma `0.99`, actor learning rate `0.0001`, critic learning rate `0.0003`, conservative weight `10.0`, 10 action samples, 2 critics, and tau `0.005`.

## Validation results

A validation tuning grid has not yet been executed. Final CQL hyperparameters remain provisional until grid results are recorded.

## State-ablation observations

No state-ablation results exist yet. Comparisons will be restricted to medium-budget, shaped-reward runs and matched full-state models with seeds `0–2`.

## Limitations

- The final run matrix uses only 3 seeds, so seed-level variance and bootstrap-like uncertainty will have limited statistical power.
- The behavior policy and transition coverage may limit offline generalization.
- Offline validation is replay-environment performance and may differ from live AuctionNet conditions.
- CPA and conversion metrics depend on the shared sampled-conversion simulator.
- No held-out test split has been used or reported in this track.
- The compute estimate for the pilot suggests that a 200,000-step run would take about 62 minutes, with the 18 main matrix runs requiring roughly 18.6 hours and the 3 state-ablation runs another 3.1 hours. This may impact deadline feasibility.

## Compute estimate

The 5,000-step pilot took 93.38 seconds. Scaling linearly, a 200,000-step run is estimated at about 62 minutes on this machine. The 18 main matrix runs would therefore take roughly 18.6 hours, and the 3 state-ablation runs another 3.1 hours, before tuning or reruns. This deadline may not fit a sequential 21-run launch. Priority should be seed 0 across all 18 main settings first, then medium/shaped seeds 0–2 for the ablation, followed by seeds 1 and 2 for the main matrix.

## Deadline matrix mode

For the December 20 deadline, the 21-run matrix uses 50,000 CQL steps per run rather than the 200,000-step online-style default. This horizon matches the completed validation tuning horizon and substantially reduces training time while preserving all 3 budgets, 2 reward variants, 3 seeds, and 3 medium/shaped state-ablation runs. Execution priority is seed 0 across the 18 main runs, followed by the 3 state-ablation runs, then seeds 1 and 2. GPU runs should use `CQL_DEVICE=cuda:0`; checkpoints and curves are saved every 5,000 steps.

## Maximum-speed deadline matrix mode

To fit the December 20 deadline, the 21-run matrix uses 5,000 CQL gradient steps per run, matching the completed pilot horizon. It preserves all budgets, reward variants, seeds, and the state ablation, but is a shorter-horizon deadline experiment rather than the original 200,000-step training protocol. GPU checkpoints and validation results are saved every run and remain resumable.
