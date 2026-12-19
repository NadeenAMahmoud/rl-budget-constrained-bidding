# Phase 1–2 — Shared Experimental Contract (Updated for Revised Scope)

**Owner:** Abdelrahman  
**Status:** Updated with Khaled's patched handoff (`env_version = 2026-12-18`) and Nadeen's frozen Online RL config. Revised 3-seed scope **requires mentor confirmation**.

## 1. Confirmed decisions vs. pending approvals

| Decision | Value / Source | Status |
|---|---|---|
| Primary objective | `total_conversions` (AuctionNet has no revenue/ROAS data; equal value per conversion) | **Confirmed** (Khaled `config.json`, Nadeen `MDP_specification.md`) |
| ROAS vs. CPA | Report `cpa`, `cpa_violation`, and official `score`; ROAS unavailable | **Confirmed** |
| Environment version | `ENV_VERSION = "2026-12-18"` (float64 hard-budget fix, exact `total_spend > budget`) | **Confirmed** |
| Data fingerprint | `9af738468a61994e` (matches both Khaled handoff and Nadeen `frozen_config.json`) | **Confirmed** |
| Full-study splits | `train: 7–12` (288 ep), `val: 13–15` (144 ep; 96-ep fixed subset), `test: 16–19` (192 ep) | **Confirmed** |
| Action bound & price | `max_bid_coef = 12.5` (q95 rule, finalized), `price_source = "competitor"`, `reserve_price = 0.0001` | **Confirmed** |
| Budgets | `low = 0.5x`, `medium = 1.0x`, `high = 2.0x` reference budget, hard budget mode | **Confirmed** |
| Evaluation seed / subset | `eval_seed = 1000`, `max_val_episodes = 96`, `max_test_episodes = null`, `episode_subset_seed = 0` | **Confirmed** |
| Reward equations | `raw` and `shaped` in `online_rl/online_rl/rewards.py` (`normalize=True, use_expected=False, target_utilization=0.8, underspend_coef=1.0, cpa_coef=1.0`) | **Confirmed** |
| Revised RL matrix | 18 main (`3 budgets × 2 rewards × 3 seeds`) + 3 state ablation (`medium / shaped`, seeds `0, 1, 2`, removing `budget_left_ratio`, `remaining_budget_ref`, `last_spend_ref`) = **21 runs per RL method (42 total)**; **0 soft-budget runs** | **Pending mentor confirmation** (3 seeds reduce statistical power; state ablation applies only to `medium / shaped`) |

## 2. Method roster

1. `fixed` (Khaled)
2. `value_proportional` (Khaled)
3. `pid` (Khaled)
4. `lp_pacing` (Abdelrahman)
5. `contextual_bandit` (Abdelrahman — Disjoint LinUCB)
6. `online_rl` (Nadeen — SAC)
7. `offline_rl` (Yasmin — CQL)

All methods share the patched environment (`2026-12-18`), hard-budget constraint, temporal splits, `max_bid_coef = 12.5`, `price_source = "competitor"`, `eval_seed = 1000`, and held-out test episodes.

## 3. Episode-level result contract

Use `experiments/result_schema.py` (`REQUIRED_COLUMNS`, `normalize_episode_results`, `validate_results`) and Khaled's `SUMMARY_KEYS`.

Required metadata columns: `method`, `run_id`, `split` (`val`/`test`), `budget_level` (`low`/`medium`/`high`), `reward_type` (`raw`/`shaped`/`not_applicable`), `seed`, plus optional `state_variant` (`full`/`no_budget`/`not_applicable`), `env_version`, `data_fingerprint`, `run_config_fingerprint`.

Required numeric/episode columns: `period`, `advertiser`, `budget`, `total_spend`, `total_conversions`, `budget_utilization`, `hard_budget_violation`.

## 4. Revised-matrix test gate

Enforced in code by `evaluation/test_gate.py`. Held-out test evaluation of the full 7-method comparison stays **blocked** until:
- `env_version == "2026-12-18"` and `data_fingerprint == "9af738468a61994e"`
- All 5 non-RL methods have frozen validation selections
- Both RL methods (`online_rl`, `offline_rl`) have all **21 valid runs** (18 main + 3 `medium/shaped` state-ablation runs, seeds `0, 1, 2`)
- Zero hard-budget violations across validated runs
- `mentor_confirmed_three_seeds == True`
