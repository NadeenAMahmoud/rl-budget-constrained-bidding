# Paper Contribution Outline — Abdelrahman Shady (Updated Revised Scope)

> **Rule:** Only validation-split numbers (periods 13–15, 96 episodes) are recorded here. Do **not** insert held-out test claims or 7-method conclusions until test evaluation completes after RL delivery and mentor confirmation.

---

## 1. Related Work (Draft Structure)
- **Budget-Constrained Real-Time Bidding (RTB):** Fixed bidding, value-proportional bidding (`bid = coef * pValue * CPA`), PID feedback pacing, and LP primal-dual shadow-price pacing.
- **Bandits & Reinforcement Learning for Auto-Bidding:** One-step contextual bandits (Disjoint LinUCB, $\gamma = 0$) vs. sequential MDPs ($\gamma = 1.0$) in AuctionNet (online SAC vs. offline CQL).
- **Rigorous RL Evaluation:** IQM and bootstrap 95% CIs (Agarwal et al., 2021) with run/seed-level aggregation to avoid episode-level pseudoreplication.

---

## 2. Advanced Non-RL Baselines (Methods Section — Implemented & Validated)
- **LP Pacing (`lp_pacing`):** Calibrates per-campaign shadow prices $\lambda^*$ on **training periods only (7–12)** using `v_j = pValue_j * cpa_target` and competitor prices `p_j`, selecting between static dual anchors (`q25/q40/median/q60/q75`) and online mirror-descent pacing (`dual_adaptive`) over `spend_schedule` using 20 validation trials per budget.
- **Contextual Bandit (`contextual_bandit`):** Disjoint LinUCB over a discrete grid of bid coefficients (`narrow7` / `wide8`), trained strictly on **training periods (7–12)** with normalized one-step conversion reward (`gamma = 0`, `raw` and `shaped` variants) and evaluated **frozen greedy** on validation/test.

---

## 3. Evaluation Pipeline & Revised-Scope Protocol
- **Environment:** Patched `AuctionEnv` (`ENV_VERSION = 2026-12-18`, float64 hard-budget fix, `data_fingerprint = 9af738468a61994e`, `price_source = competitor`, `max_bid_coef = 12.5`).
- **Chronological Splits:** Train `7–12` (288 ep), Validation `13–15` (144 ep; fixed 96-ep subset), Held-out Test `16–19` (192 ep; untouched).
- **Metrics:** Primary metric `total_conversions` (AuctionNet has no revenue/ROAS data). Secondary metrics: `total_spend`, `budget_utilization`, `aggregate_cpa`, `cpa_violation_rate`, `hard_budget_violations`, official `score`, `last_tick`.
- **Revised Matrix:** `3` budgets (`0.5x`, `1.0x`, `2.0x`) × `2` rewards (`raw`, `shaped`) × `3` seeds (`0, 1, 2`) = 18 main runs + 3 `medium/shaped` state-ablation runs (removing `budget_left_ratio`, `remaining_budget_ref`, `last_spend_ref`) = **21 runs per RL method (42 total; 0 soft-budget)**.
- **Test Gate:** Enforced by `evaluation/test_gate.py`; blocks test evaluation until all 5 non-RL baselines are frozen, both RL methods deliver 21/21 valid runs with 0 hard-budget violations, and the mentor confirms the 3-seed scope.

---

## 4. Empirical Comparisons & Failure Analysis
- **Validation-Only 5 Non-RL Benchmark (Complete — `results/advanced_baselines/non_rl_val_summary.csv`):**
  - Low / Medium / High mean conversions: `fixed` (9.60 / 18.60 / 35.04), `contextual_bandit` (14.18 / 24.80 / 50.80), `value_proportional` (16.93 / 30.89 / 53.69), `lp_pacing` (17.07 / 30.56 / 53.88), `pid` (18.42 / 34.78 / 60.36).
  - Key insight: `lp_pacing` substantially reduces CPA violation rate vs. `value_proportional` across all budgets (0.292 vs 0.521 on low; 0.438 vs 0.490 on medium; 0.625 vs 0.813 on high). `contextual_bandit` beats `fixed` decisively (+4.6 to +15.8 conv) but exhausts budgets early (mean `last_tick` 17.2–26.0) due to $\gamma = 0$.
- **Held-out Test 7-Method Comparison (`low/medium/high`, `raw` vs. `shaped`, state ablation):** `[TODO — blocked until Nadeen 21 SAC runs, Yasmin 21 CQL runs, and mentor 3-seed confirmation]`
- **Limitations:** Replay assumption (fixed competitor bids), ignored slot exposure, equal value per conversion (no revenue/ROAS), reduced statistical power from 3 seeds, and state ablation limited to `medium / shaped`.
