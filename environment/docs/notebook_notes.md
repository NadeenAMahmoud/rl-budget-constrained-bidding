<!-- Original methodology and operating notes retained separately for reference. -->

# Khaled: data, environment and classical baselines

Owner: Khaled Mohasen. One notebook, sections in order:

1. Kaggle setup
2. Execution controls and resource checks
3. Data acquisition and EDA (training period only)
4. Preprocessing and temporal splits
5. Action bounds and environment verification
6. Classical baselines
7. Save outputs for Nadeen

Default mode is the small feasibility pilot (train 7, validation 8, test 9) with downloads disabled.
The pilot only checks technical feasibility; it is not the research experiment. The full study uses train 7-12, validation 13-15, test 16-19.
Pilot and full-study outputs are written to separate folders (`outputs/pilot`, `outputs/full`).

## 1. Kaggle setup

## 2. Execution controls and resource checks

- `MODE`: `"pilot"` (feasibility only) or `"full"` (research experiment).
- `ALLOW_DOWNLOAD`: must be set to `True` by you before any archive is downloaded.
- `DELETE_ARCHIVE_WHEN_DONE`: an archive is deleted only after every needed period in it is processed and verified.
- `RUN_EDA`: development EDA on the training period (needs the raw file of that period).
- `RESTORE_PREVIOUS_OUTPUTS`: copy this mode's processed data and results from an attached earlier version of this notebook,
  so nothing is downloaded or preprocessed again.
- Raw files go to scratch space (`RAW_DIR`), which Kaggle does not save; processed outputs go to `/kaggle/working`.
- Baseline tuning and test evaluation have their own switches.

## 3. Data acquisition and EDA

Source: official AuctionNet pre-generated dataset (`pre_generated_dataset/readme_dataset.md` in https://github.com/alimama-tech/AuctionNet).
Each archive holds one or two periods. One period is extracted at a time (disk checked first, size and header verified). The archive is kept until every needed
period in it is processed and verified, then removed. Development EDA uses one training period only and runs only with `RUN_EDA = True`.

## Load one period

## Campaigns, advertisers and opportunities

## Temporal distribution

## Value, bid and price distributions

## Verify auction mechanics

Checks the documented rules: three slots are given to the three highest bids, `leastWinningCost` is the 4th highest bid,
a winner in slot k pays the (k+1)-th bid, and exposure probabilities are 1.0, 0.8 and 0.6 (official `BiddingEnv`).

## Spending patterns

## Campaign-level statistics

## Findings

Write the findings from the outputs above (do not fill in before running):

- Schema: does it match `readme_dataset.md`? Extra or missing columns?
- Data quality: missing values, duplicates, invalid values, incomplete opportunities (rows per opportunity != 48).
- Auction mechanics: share of rows matching the 4th-highest-bid rule, the GSP cost rule and slot exposure rates.
- pValue calibration.
- Budgets, targets and whether advertisers repeat across periods.
- Spending: early exhaustion, utilization, CPA violations of the logged agents.
- Recommended preprocessing (section 4) and the bid coefficient range (section 5).
- Limitations: logs show outcomes only for the logged bids; counterfactual auctions need the replay assumption (competitor bids fixed).

## 4. Preprocessing and temporal splits

One period at a time: raw csv -> cleaning -> competitor price -> one folder of arrays per period -> verification -> manifest.
A period counts as complete only when its manifest exists, matches the preprocessing fingerprint and split, and every array
has a valid shape (`check_period`). Manifests are written last, so interrupted work is redone, never accepted.

Cleaning (documented decisions):

- an opportunity is removed when any of its rows has a missing or infinite value, a negative price or sigma, a step outside 0-47,
  a wrong period index, a non-integer id, budget or CPA <= 0, or a duplicated (step, opportunity, advertiser) key;
- an opportunity is removed when it does not contain every advertiser of the period (count check plus id check);
- pValue is clipped to [0, 1] and negative bids are set to 0 (official `run_test.py`); extreme but valid values are kept;
- budget, CPA and category must be constant per advertiser within a period (otherwise the notebook stops).

Integer columns (ids, steps, period) are converted only after the checks above; invalid values remove the opportunity and
are never truncated.

Whole periods are read at once (selected columns, float32): the competitor price needs all bids of an opportunity, and the
row order of the files is not documented, so chunked reading could split opportunities. `check_ram` stops the notebook before
reading if a period is unlikely to fit in RAM (a heuristic, not a guarantee); in that case use a machine with more RAM.
Rows are never sampled, because that would break auctions and campaign trajectories.

### Competitor price (project modification)

With the other bids fixed, an advertiser gets a slot when its bid reaches the 3rd highest bid of the other advertisers.
If its logged bid was in the top three, that threshold is the 4th highest bid overall (= `leastWinningCost`); otherwise it
is the 3rd highest bid overall. The official offline evaluation charges `leastWinningCost` to everybody; this variant is
selected with `price_source = "competitor"` and is not the official rule (`"official_lwc"` reproduces it).
Prices below the reserve price are raised to it. Prices are hidden from the agent and only used to resolve auctions.

### Process every period (resumable)

### Reference statistics from training periods only

## 5. Action bounds and environment verification

Rule (fixed before looking at results): `max_bid_coef` = the configured quantile (default q95) of price / (pValue x CPA) over
training opportunities with estimated value above `VALUE_EPS`, rounded up to 0.5, using the price rule selected in the config.
Opportunities with zero or near-zero estimated value cannot be won by value-based bids at any finite coefficient; their share is
reported. The bound must be finite and at most `max_allowed`; otherwise the notebook stops for review. Baselines and RL use the same bound.

### Unit tests (synthetic fixtures with manual calculations)

### Environment on real episodes

### Budget levels

A high constant coefficient shows how much of the budget can be spent at all (validation episodes).
If the high level cannot be spent even at the maximum coefficient, extra budget has no effect in this replay setting.

### Price rule comparison

`competitor` (project variant) vs `official_lwc` (official offline rule), same policy and seeds.

## Notes for the report

- Unsupported proposal state features: none removed; "available competition information" is the mean logged leastWinningCost of the previous step (the official agents also receive it as history).
- Replay assumption: competitor bids do not react to our bids; exposure (slot probabilities) is ignored, as in the official offline evaluation.
- Soft-budget variant (`budget_mode="soft"`): spending may exceed the budget up to `soft_spend_cap` x budget; used only for Nadeen's Ablation C.

## 6. Classical baselines

- Fixed bidding: the same bid for every opportunity, bid = coef * flat_pvalue * CPA (env `bid_type="flat"`).
- Value-proportional bidding: bid = alpha * pValue * CPA with a constant alpha.
- PID pacing: alpha changes each step to follow the traffic-proportional spend schedule (training periods).

Tuning protocol: `n_trials` candidates per baseline and budget level, evaluated on the shared validation subset
(`max_val_episodes`, `episode_subset_seed`, same seeds as Nadeen's RL evaluation), selection by `selection_metric`.
The selection is saved before any test evaluation; the test switch is separate.

Protocol shared with Nadeen's RL agent: both use the same validation episodes, seeds and business metrics. A baseline's
parameters (coefficient, PID gains) are its fitted policy, so they are chosen per budget level, as the RL agent's weights are
trained per budget level. The RL agent's hyperparameters (learning settings) are tuned once at the medium budget and shared
across levels. The two tuning budgets are not equal (baselines: 20 evaluated settings per level; RL: 6 + 3 trained settings);
this is reported as a limitation, not as equal effort.

### Test evaluation of the selected configurations (after selection is saved)

Cross-method comparisons with confidence intervals are not done here (Abdelrahman's task).

## 7. Save outputs for Nadeen

The handoff folder is `outputs/<mode>/` inside this notebook's output. It holds `run_config.json` (the only source of data,
split, environment and action-bound settings for Nadeen), `data/processed/`, a copy of the environment code in `code/`,
EDA and baseline results, and `khaled_handoff.json`, written last.
Save a Kaggle version of this notebook, then add its output to Nadeen's notebook as an input.
