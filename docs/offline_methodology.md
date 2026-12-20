# Offline RL Methodology

## Protocol

All offline experiments use Khaled's patched shared environment and hard-budget episode rule. The environment version is `2026-12-18`. Temporal periods are `train = 7–12`, `val = 13–15`, and `test = 16–19` in the full configuration. The held-out test split is never loaded by offline training or tuning.

Budget levels are confirmed from the shared configuration: low `0.5x`, medium `1.0x`, and high `2.0x` the reference campaign budget. “Medium” therefore means `1x`.

## Dataset construction

Offline transitions are generated from the processed training periods only. The behavior policy is a value-proportional policy with coefficient `1.0`:

`bid = coefficient × pValue × CPA_target`

Actions are stored in the environment's normalized `[-1, 1]` action space. Each transition stores observation, action, reward, next observation, and termination. Reward variants use the shared `raw` and `shaped` functions already used by the team. Datasets are generated separately for low, medium, and high budgets and for full-state versus no-budget-feature state variants.

The generator will not claim or fabricate dataset size. Its manifest records transitions, episodes, mean/max episode length, behavior policy, budget, reward, state variant, and observation/action shapes after the Khaled handoff is available.

## Algorithm

Conservative Q-Learning (CQL) is the offline algorithm. CQL trains an actor and two critics while penalizing high estimated values for out-of-distribution actions. Training is run only on the generated transition datasets.

## State, action, and rewards

The full state contains time remaining, remaining-budget ratio, remaining budget relative to the reference, recent spend/value, current value/traffic, market-price ratio, recent win rate, and the last action. The state ablation removes `budget_left_ratio`, `remaining_budget_ref`, and `last_spend_ref`, matching the shared frozen online configuration.

The action is one scalar bid coefficient mapped to `[0, max_bid_coef]`. The raw reward is normalized conversion reward. The shaped reward additionally penalizes underspending at episode termination and CPA violations.

## Hard-budget constraint

The environment charges a float64 running spend total and clips wins that would exceed the campaign budget. It terminates before spending beyond the cap. All validation rollouts assert zero hard-budget violations.

## Tuning protocol

CQL tuning is performed only on medium-budget validation episodes. Held-out test episodes are excluded from every tuning and selection decision. The explicit grid is:

- conservative weight: `2.0`, `5.0`, `10.0`
- actor learning rate: `0.0001`, `0.0003`
- critic learning rate: `0.0003`
- batch size: `256`
- gamma: `0.99`

This is 6 configurations per reward variant. The tuning grid uses medium budget, both raw and shaped rewards, 50,000 CQL steps, and seed `0`. The selected hyperparameters are frozen in `offline_rl/experiments/offline_cql.json` only after validation results are recorded.

## Run matrix

The main matrix contains 3 budgets × 2 reward variants × 3 seeds = 18 runs. The state ablation contains medium budget, shaped reward, seeds `0–2`, and removes budget features = 3 runs. The ablation models are trained independently; matched medium/shaped/full-state models are reused only for comparison, not retraining.

For the December 20 deadline, the completed matrix used 5,000 CQL updates per run on CUDA. This shorter horizon is explicitly identified as `deadline_5k_validation_tuned` and is not described as equivalent to a longer 200,000-step protocol. Hyperparameters remain those selected from the separate 50,000-step validation tuning grid.

## Resumption and exports

The runner skips finished records, writes a model checkpoint and training-curves CSV for every run, and saves a per-run JSON record plus CSV status/export. Only validation episode metrics are used for selection and findings. The evaluation branch has no implementation-specific result schema in the available branch, so offline exports use `results/offline/per_run_records.csv` and `record.json` with documented fields.
