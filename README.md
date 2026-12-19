# When Does Reinforcement Learning Help Budget-Constrained Real-Time Bidding?

A controlled empirical study using AuctionNet, developed for the Scientist track of a reinforcement learning course at Zewail City.

## Research objective
Evaluate when sequential reinforcement learning improves total conversion value over tuned non-RL bidding strategies under a campaign budget. We investigate budget size and reward design first, with data scarcity and market shifts as extensions.

## Methodology
- Benchmark: AuctionNet; iPinYou is an optional feasibility-dependent extension.
- Environment: Gymnasium-compatible campaign simulator, with a shared state, action, and reward interface.
- RL: one online and one offline method, selected after pilot experiments.
- Non-RL baselines: fixed bidding, value-proportional bidding, PID pacing, LP pacing, contextual bandit.
- Evaluation: temporal train/validation/test splits, equal validation tuning budgets, at least five seeds per RL setting, mean, interquartile mean and bootstrap 95% confidence intervals.
- Primary metric: total conversion value. Secondary metrics: spend, budget utilization, ROAS or cost per conversion, and official benchmark score where applicable.

## Experimental scope
The planned core experiment contains 60 training runs (2 RL methods × 3 budget levels × 2 reward designs × 5 seeds), excluding tuning, additional state ablations and soft-budget experiments. Test data must not be used for tuning. Results and conclusions will be added after experiments are completed.

## Repository structure
| Directory | Purpose |
| --- | --- |
| `data/` | Acquisition, exploration and preprocessing |
| `environment/` | Shared Gymnasium environment and tests |
| `baselines/` | Five non-RL strategies |
| `online_rl/` | Online RL training and ablations |
| `offline_rl/` | Offline data, training and ablations |
| `evaluation/` | Shared metrics and statistical comparisons |
| `experiments/` | Experiment configurations and seed registry |
| `results/` | Generated tables, figures and summaries |
| `docs/` | MDP and project documentation |
| `paper/` | Research manuscript |

## Team and collaboration
Four team members own data/environment, online RL, offline RL, and evaluation/advanced baselines respectively. Use feature branches and pull requests; document shared interface changes before merging.

## Milestones
| Week | Deliverable |
| --- | --- |
| 4 | Proposal and mentor agreement |
| 7 | MDP, environment and non-RL baseline results |
| 10 | Working RL agent, training curves and mentor verification |
| 14 | Final manuscript, repository, mentor comment and demo preparation |

## Project status
Initial repository scaffold with Phase 1 evaluation utilities and preparation artifacts. No completed full-study experiments, trained weights, or benchmark comparison results are included yet. The shared AuctionNet environment and approved full-study configuration are still required for integration.

### Phase 1 additions (Abdelrahman)
- `docs/phase1_experimental_contract.md`: shared metrics, leakage controls, and decisions awaiting team approval.
- `experiments/result_schema.py`: episode-result validation and safe CPA/ROAS derivation.
- `experiments/run_config_template.json`: explicitly unapproved template; unknown values are marked pending.
- `baselines/phase1_policy_prototypes.py`: environment-agnostic LP dual and LinUCB prototypes.
- `baselines/PHASE1_ADVANCED_BASELINES.md`: formulations, assumptions and integration gates.
- `docs/phase1_abdelrahman_next_steps.md`: handoffs and next actions.

The new policy prototypes are unit-tested in isolation only. They are not integrated with AuctionNet and must not be described as benchmark results. The primary objective and genuine conversion-value definition remain pending team approval.

## Reference
[AuctionNet: A Novel Benchmark for Decision-Making in Large-Scale Games](https://arxiv.org/abs/2412.10798).
