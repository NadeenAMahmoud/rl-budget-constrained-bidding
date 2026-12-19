# Online Reinforcement Learning

> Budget-constrained real-time bidding · AuctionNet · Scientist Track

**Nadeen Ayman** · Zewail City · Fall 2026

This module investigates whether an online reinforcement learning agent can learn effective bidding decisions under a fixed advertising budget, and how reward design and budget-aware observations affect its performance. It is part of the team project *When Does Reinforcement Learning Help Budget-Constrained Real-Time Bidding?*

The agent learns by interacting with a replay simulator built from AuctionNet logs, rather than placing bids in a live advertising market.

## Methodology

```mermaid
flowchart LR
    A["AuctionNet\nReplay data"] --> B["Auction\nEnvironment"]
    B -->|Observation and reward| C["SAC agent"]
    C -->|Bid coefficient| B
    C --> D["Validation and\nheld-out evaluation"]
```

| Component | Implementation |
| :--- | :--- |
| Environment | Gymnasium, competitor-price replay, hard-budget enforcement |
| State | 11 observation features, including time, budget, traffic and auction history |
| Action | Continuous bid coefficient derived from a normalized action in [-1, 1] |
| Reward | Simulated conversions, optionally shaped by underspend and CPA penalties |
| Episode | One advertiser campaign, up to 48 decision steps |
| Algorithms | PPO and SAC pilot; SAC selected for the final study |
| Framework | Stable-Baselines3, PyTorch, Gymnasium |

The primary objective is to maximize total simulated conversions without exceeding the campaign budget. CPA (cost per acquisition) is used instead of ROAS because the benchmark does not contain revenue data.

### Data split

| Split | AuctionNet periods | Episodes |
| :--- | :--- | ---: |
| Training | 7–12 | 288 |
| Validation | 13–15 | 144 |
| Test | 16–19 | 192 |

Tuning uses a fixed 96-episode validation subset. The held-out test set is reserved for final evaluation after the protocol and models are frozen. Data preparation and the patched environment are provided by the shared environment module.

## Algorithm selection

PPO and SAC were compared using two seeds per algorithm. SAC was selected based on mean validation conversions.

| Algorithm | Mean conversions | Seed SD |
| :--- | ---: | ---: |
| PPO | 22.16 | 2.31 |
| **SAC** | **29.69** | 2.22 |

The pilot is a preliminary algorithm-selection experiment, not a final comparison against the non-RL baselines.

### Frozen training configuration

| Parameter | Value |
| :--- | :--- |
| Learning rate | 0.0003 |
| Replay buffer size | 200,000 |
| Learning starts | 1,000 steps |
| Batch size | 256 |
| Discount factor (gamma) | 1.0 |
| Target update coefficient (tau) | 0.005 |
| Entropy coefficient | Automatic |
| Hidden layers | [128, 128] |
| Main training timesteps | 200,000 per run |
| Target budget utilization | 0.80 |
| Underspend / CPA penalty coefficients | 1.0 / 1.0 |

See [frozen_config.json](results/online_rl/frozen_config.json) for the original frozen tuning artifact. The revised experiment scope selects a subset of its original seeds without retuning.

## Experimental design

The revised submission plan reduces the original 54 remaining runs to 21 while retaining all three budget levels and both reward functions.

| Experiment | Design | Runs |
| :--- | :--- | ---: |
| Main experiments | 3 budgets × 2 rewards × 3 seeds | 18 |
| State ablation | Medium budget, shaped reward, 3 matching seeds | 3 |
| Soft-budget ablation | Excluded from revised submission scope | 0 |
| **Total** | **Seeds: 0, 1, 2** | **21** |

Budget multipliers are 0.5×, 1× and 2× the reference campaign budget. The state ablation removes `budget_left_ratio`, `remaining_budget_ref` and `last_spend_ref`; its comparison uses the matching full-state main runs. Raw rewards maximize conversions, while shaped rewards also penalize underspend and violations of the target CPA at episode termination.

The revised protocol reduces the original five-seed design to three seeds; confirmation was recorded before test evaluation. State-ablation findings are limited to the medium-budget setting.

## Final held-out results

All 21 required runs completed, and all were evaluated on the same 192 held-out episodes (periods 16–19). Values are mean conversions per episode ± sample standard deviation across three training seeds.

| Budget | Raw reward | Shaped reward |
| :--- | ---: | ---: |
| Low | 16.95 ± 0.73 | 16.89 ± 0.60 |
| Medium | 32.84 ± 1.41 | 31.66 ± 0.38 |
| High | 60.55 ± 1.34 | 59.41 ± 0.38 |

Raw reward had higher mean conversions at all three budget levels in this experiment; statistical significance has not been established. The shaped reward also did not reduce the observed CPA violation rates on average. Hard-budget violations were zero across all 4,032 test rollouts (3,456 main and 576 reduced-state rollouts). These rollouts reuse the same 192 test episodes and are not independent observations.

### State ablation

| Medium budget, shaped reward | Mean conversions | Mean budget utilization | Mean aggregate CPA |
| :--- | ---: | ---: | ---: |
| Full state | 31.66 | 98.88% | 97.46 |
| Reduced state | 16.81 | 99.93% | 185.97 |

Removing the explicit budget features reduced mean conversions by 46.9%. This is a descriptive result for the medium-budget shaped-reward setting, not a claim across all settings. Remaining features still carry indirect budget information (the validation diagnostic reported R² = 0.906).

### Current status

- [x] Reward tests, pilot and tuning
- [x] 18 main runs and 3 state-ablation runs
- [x] Model artifacts saved and final test gate passed
- [x] Held-out evaluation, training curves and failure diagnostics
- [ ] Team-level comparison with offline RL and non-RL baselines, IQM and bootstrap confidence intervals

Final test tables are in [results/online_rl/evaluation](results/online_rl/evaluation). Use the saved final run rather than the earlier recovered validation evidence. The revised scope was confirmed by the team member before the evaluation and is recorded as confirmed in the run manifest.

## Repository structure

```text
online_rl/                         # This module
├── 02_online_rl.ipynb             # Executed notebook
├── online_rl/
│   ├── __init__.py
│   ├── rewards.py                 # Reward functions
│   ├── rl_utils.py                # Training and evaluation utilities
│   ├── test_rewards.py            # Reward unit tests
│   └── parallel.py                # Independent GPU workers
├── experiments/
│   └── config.json                # Shared and revised experiment settings
├── docs/
│   ├── MDP_specification.md
│   └── references.md
├── results/online_rl/
│   ├── selected_algorithm.json
│   ├── frozen_config.json
│   ├── pilot_tuning_validation.csv
│   ├── scope_revised.json
│   ├── evaluation/
│   ├── figures/
│   └── final_runs/
├── RUN_INSTRUCTIONS.md
├── requirements.txt
└── README.md
```

## Reproduce the experiments

1. Open [02_online_rl.ipynb](02_online_rl.ipynb) in Kaggle.
2. Attach the patched full-study output from `Khaled - Final Patched`, the optimized helper files and exactly one valid Online RL backup.
3. Use GPU T4 ×2 and enable Internet if dependencies need installation. Disable all `RUN_*` training and evaluation flags for the initial restore check.
4. Verify that the 4 pilot, 12 hyperparameter-tuning and 6 reward-tuning runs are restored and that the frozen configuration matches.
5. Set `SCOPE = "revised"`, keep `RUN_BENCHMARK = False` after the benchmark, and enable `RUN_MAIN` and `RUN_ABLATIONS` with `TRAIN_GPUS = [0, 1]` when both GPUs are available and validated.
6. Use **Save Version → Save & Run All (Commit)** for long training runs. Download and verify the backup from the completed version's Output tab; local session backups alone are not durable.
7. Enable `RUN_TEST_EVALUATION` only after mentor confirmation and verification of every required model. Keep the training flags disabled during final evaluation.

Full restoration and execution instructions: [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md).

### Evaluation and limitations

The module reports conversions, spend, budget utilization, CPA, CPA violation rates, overspend and the AuctionNet score where applicable. Final cross-method statistics, including IQM and bootstrap 95% confidence intervals, are handled by the team's evaluation module.

The replay simulator uses fixed logged competitor prices and sampled conversions, so it does not capture competitors reacting to a new bidding policy. Results cannot be assumed to generalize directly to live advertising markets. The revised three-seed design also limits statistical precision.

## References and documentation

- [MDP specification](docs/MDP_specification.md)
- [Project references](docs/references.md)
- [Algorithm-selection results](results/online_rl/selected_algorithm.json)
- [Pilot and tuning validation results](results/online_rl/pilot_tuning_validation.csv)
- [AuctionNet benchmark paper](https://arxiv.org/abs/2412.10798)

---
*Online RL module · Budget-Constrained Bidding Research Project*
