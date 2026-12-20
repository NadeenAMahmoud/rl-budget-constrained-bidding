# Phase 1 — Team Dependency Checklist

This checklist records the exact files, interface details, and experimental decisions needed from Khaled, Nadeen, and Yasmin before starting **Phase 2** (implementing and tuning LP pacing and contextual bandits in the shared environment) and **Phase 3** (integrating and comparing all seven methods).

> **Note:** Based on inspecting [`data/01_khaled_data_env_classical_baselines.ipynb`](../data/01_khaled_data_env_classical_baselines.ipynb) (pilot run) and the repository scaffold. Do not assume or invent any missing files or rules until confirmed here.

---

## 1. From Khaled (Data, Environment & Classical Baselines)

### Missing Code & Config Files (Blocks Phase 2)
In Cell 3 of Khaled's notebook, the following files were copied from a Kaggle dataset (`nadeenmahmoud3/rl-khaled-final` / `RL_Khaled_Final.zip`), which are not yet in the GitHub repository:
- [ ] `environment/__init__.py`
- [ ] `environment/auction_env.py`
- [ ] `environment/test_environment.py`
- [ ] `baselines/__init__.py`
- [ ] `baselines/classical_baselines.py`
- [ ] `experiments/config.json`
- [ ] `requirements_khaled_nadeen.txt`

### Questions & Confirmations Needed
- [ ] **Full-study splits & config:** The notebook ran in `MODE = "pilot"` (`train=[7]`, `val=[8]`, `test=[9]`) with `RUN_BASELINE_TEST = False`. Confirm the full-study period splits in `experiments/config.json` (documented as `train: 7–12`, `val: 13–15`, `test: 16–19`) and share full-study `run_config.json` / `preprocessing_config.json`.
- [ ] **Conversion value & ROAS definition:** Khaled's `run_episode` summary reports `total_conversions`, `total_expected_conversions`, `total_spend`, `budget_utilization`, `cpa`, `cpa_violation`, `hard_budget_violation`, `overspend`, `score`, `last_tick`, and `episode_reward`. Confirm with the team:
  - Is primary **"conversion value"** measured as `total_conversions` (or `total_expected_conversions`, or `total_conversions * CPAConstraint`)?
  - How is **ROAS** defined (if `CPAConstraint` is treated as conversion value, or whether we report `cpa` and official `score` instead)?
- [ ] **Locked environment rules:** Confirm whether `price_source = "competitor"`, `max_bid_coef` (15.0 in pilot), `reserve_price`, and `budget_levels` (`low=0.5x`, `medium=1.0x`, `high=2.0x`) are final for the full study.
- [ ] **Episode data access for LP pacing:** Confirm whether `make_env` / `env.get_episode(i)` exposes training-period `pValue`, `cpa`, `price`, and `tick_start` arrays so LP pacing can fit its dual variable $\lambda$ on training periods without touching validation/test data.
- [ ] **Classical baseline outputs:** Share final validation `selection.json` and test `test_episodes.csv` / `test_summary.csv` from `MODE = "full"` once run.
- [ ] **iPinYou extension:** Confirm whether iPinYou is confirmed feasible or dropped.

---

## 2. From Nadeen (MDP, Reward Design & Online RL)

- [ ] **Selected Online RL algorithm** (after pilot experiments) and hyperparameter tuning summary (e.g., tuned on `medium` budget as noted in Khaled's Cell 106).
- [ ] **Exact reward definitions:** Formulas and scaling for both `raw` and `shaped` reward designs, plus any state or soft-budget ablation settings.
- [ ] **Seeds & validation protocol:** Confirm the 5 random seeds for the `3 budgets × 2 rewards × 5 seeds = 30 runs` matrix, plus `eval_episode_indices` and `eval_seed` for validation and test evaluation.
- [ ] **Code & saved outputs (`online_rl/`):** Training/evaluation script, run configs, and per-episode test evaluation CSV (matching the shared `run_episode` / `evaluate_policy_episodes` schema, tagged with `method`, `budget_level`, `reward_type`, `seed`).

---

## 3. From Yasmin (Offline RL)

- [ ] **Selected Offline RL algorithm** (after pilot experiments) and key hyperparameters.
- [ ] **Offline dataset construction:** Confirm which periods and logged behaviors were used to construct transitions, and whether any low-data scarcity experiments are included.
- [ ] **Alignment check:** Confirm that Yasmin's environment wrapper uses the exact same `raw` and `shaped` reward definitions, 11-feature state representation (or document any differences), `max_bid_coef`, and `price_source` as Khaled and Nadeen.
- [ ] **Code & saved outputs (`offline_rl/`):** Training/evaluation script, run configs, and per-episode test evaluation CSV across the 30 core runs (`3 budgets × 2 rewards × 5 seeds`).

---

## 4. Phase Gate Summary

| Dependency | Unlocks | Status |
| --- | --- | --- |
| Khaled pushes `environment/`, `baselines/`, `experiments/config.json` | **Phase 2:** Implement & tune LP pacing and contextual bandit | **Waiting** |
| Khaled shares full-study classical baseline test results | **Phase 4 (partial):** Non-RL baseline comparison | **Waiting** |
| Nadeen & Yasmin share working RL agents + test episode outputs (30 runs each) | **Phase 3 & Phase 4:** Full 7-method integration & statistical analysis | **Waiting** |
