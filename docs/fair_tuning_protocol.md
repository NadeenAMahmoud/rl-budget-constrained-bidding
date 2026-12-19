# Fair Tuning, Evaluation & Reproducibility Protocol

**Owner:** Abdelrahman Shady  
**Scope:** Shared rules across all 7 methods (Fixed, Value-Proportional, PID, LP Pacing, Contextual Bandit, Online RL, Offline RL).

---

## 1. Chronological Split Discipline (No Data Leakage)

1. **Training periods (`train`):** Used for fitting models, training RL agents, computing training reference statistics (traffic schedule, `max_bid_coef`), and fitting LP dual baselines.
2. **Validation periods (`val`):** Used **only** for hyperparameter tuning and checkpoint/configuration selection (`selection.json`).
3. **Test periods (`test`):** Held out strictly for final evaluation. **Never** tune hyperparameters, select reward shaping variants, or adjust bid bounds after viewing test results.

---

## 2. Shared Environment & Evaluation Contract

Every method must be evaluated under the same locked settings from `experiments/config.json` / `run_config.json`:
- Same `max_bid_coef`, `reserve_price`, `price_source`, and `budget_levels` (`low`, `medium`, `high`).
- Same `eval_episode_indices` and `eval_seed` for validation and test runs.
- Hard budget mode (`budget_mode = "hard"`) for all primary comparisons (soft-budget is reserved strictly for ablations).

---

## 3. Fair Tuning Rules & Reporting Asymmetry

Because non-RL baselines and RL methods have different computational costs, fairness means **transparent, pre-registered tuning budgets** and **identical validation criteria**:

1. **Pre-defined search budgets:**
   - **Non-RL baselines (`fixed`, `value_proportional`, `pid`, `lp_pacing`, `contextual_bandit`):** Each policy's parameters are fitted/selected per budget level on `val` episodes using a fixed trial cap (e.g., `n_trials = 20` matching Khaled's `classical_baselines` protocol), selected by the agreed validation metric before touching `test`.
   - **RL methods (Online RL & Offline RL):** Hyperparameters are tuned on `val` (e.g., medium budget, as documented in Khaled's notebook Cell 106) and then trained across the full core matrix (`3 budget levels × 2 reward designs × 5 seeds = 30 runs` per RL agent).
2. **No silent tuning advantage:** Record exact trial counts, wall-clock time, and search grids in `experiments/run_registry_template.csv` (and final `experiments/run_registry.csv`), and report any difference in tuning effort explicitly as a methodological limitation in the paper.

---

## 4. Reproducibility & Repository Integration Rules

1. **Random seeds:** Fix and log all seeds (`tuning_seed`, `eval_seed`, and the 5 training seeds).
2. **Artifacts & provenance:** Store small summary tables, selection configs, and figures in `results/` tagged with `run_config_fingerprint` / `data_fingerprint`; keep raw/processed AuctionNet data and heavy weights out of Git (`.gitignore`).
3. **Consistent test outputs:** Every method outputs per-episode test results with at least:
   `method`, `budget_level`, `reward_type`, `seed`, `period`, `advertiser`, `budget`, `total_spend`, `total_conversions`, `budget_utilization`, `cpa_violation`, `hard_budget_violation`, `score`, `last_tick`.
4. **Validation before aggregation:** Pass every results file through `evaluation.evaluation.validate_episode_results()` before computing summary tables or confidence intervals.
