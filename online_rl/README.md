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

The revised protocol reduces the original five-seed design to three seeds and requires mentor confirmation. State-ablation findings are limited to the medium-budget setting.

## Preliminary validation results

The following results were recovered from the executed notebook of the first completed training pass. Values are mean simulated conversions ± sample standard deviation across three seeds per setting.

| Budget | Raw reward | Shaped reward |
| :--- | ---: | ---: |
| Low | 16.79 ± 0.71 | 16.79 ± 0.87 |
| Medium | 32.68 ± 1.15 | 31.74 ± 0.50 |
| High | 58.80 ± 1.78 | 57.81 ± 0.30 |

Shaped reward did not increase mean validation conversions in these runs. A complete interpretation must also consider CPA, budget utilization, stability and the final statistical comparison. No superiority over the classical or offline RL baselines is claimed here.

### Current status

- [x] Reward implementation and tests (8/8 passed)
- [x] PPO / SAC pilot (4 runs)
- [x] Hyperparameter tuning (12 runs)
- [x] Reward tuning (6 runs)
- [x] Frozen configuration and parallel-GPU benchmark
- [x] First 21-run training pass completed; validation summaries recovered
- [ ] Persisted final model artifacts from the replacement training pass
- [ ] Final state-ablation analysis and held-out test evaluation
- [ ] Unified comparison with offline RL and five non-RL baselines

The first 21-run pass completed without reported training failures, but its final model files were lost when the interactive session ended. A replacement run is being executed as a saved Kaggle version. The recovered validation results are evidence from the earlier pass, not results from the replacement run or the test set. The 22 pilot and tuning models were backed up separately.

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
│   └── pilot_tuning_validation.csv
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
