# Paper Results & Contribution Summary — Abdelrahman Shady (FINAL)

> **Source:** Held-out test evaluation on AuctionNet periods `16–19` (192 campaigns, `eval_seed = 1000`, `ENV_VERSION = 2026-12-18`, `data_fingerprint = 9af738468a61994e`, `max_bid_coef = 12.5`, hard budget). All **10,944** test episode evaluations passed schema validation with **0 hard-budget violations** (`5 non-RL × 3 × 192 = 2,880` + `21 SAC × 192 = 4,032` + `21 CQL × 192 = 4,032`). CQL loading sanity check matched Yasmin's recorded validation mean exactly (`reproduced = 25.677083`, `recorded = 25.677083`, `abs_diff = 0.0`).

---

## 1. Main Held-Out Test Comparison (Full State, 192 Campaigns)

| Method / Arm | Low (0.5x) Mean (IQM) | Medium (1.0x) Mean (IQM) | High (2.0x) Mean (IQM) | Agg. CPA (L / M / H) | True CPA Viol. (L / M / H) | Score Mean (L / M / H) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed` | 8.95 (7.77) | 17.31 (15.08) | 34.20 (29.68) | 174.6 / 180.6 / 182.7 | 0.896 / 0.932 / 0.964 | 3.91 / 6.24 / 10.43 |
| `contextual_bandit` (LinUCB, γ=0) | 14.11 (12.43) | 25.63 (23.21) | 50.96 (45.44) | 106.6 / 116.7 / 119.5 | 0.797 / 0.870 / 0.911 | 9.48 / 14.40 / 27.35 |
| `value_proportional` | 16.96 (14.73) | 30.46 (26.50) | 53.63 (47.52) | 84.9 / 86.2 / 109.4 | 0.542 / 0.495 / 0.865 | 14.60 / 27.05 / 33.85 |
| `lp_pacing` (train-only dual) | 16.83 (14.82) | 30.29 (26.56) | 54.68 (52.02) | 73.4 / 84.3 / 105.3 | 0.260 / 0.464 / 0.620 | 16.18 / 27.52 / 38.13 |
| `offline_rl` (`CQL`, raw, 3 seeds) | 15.76 (14.22) | 27.63 (25.78) | 41.29 (40.35) | **66.5** / 72.7 / **73.9** | **0.226** / 0.189 / 0.146 | 15.43 / 27.22 / 41.01 |
| `offline_rl` (`CQL`, shaped, 3 seeds) | 15.88 (14.12) | 27.37 (25.62) | 41.73 (40.78) | 68.1 / **72.0** / 73.9 | 0.233 / **0.175** / **0.142** | 15.50 / 27.00 / 41.42 |
| `online_rl` (`SAC`, raw, 3 seeds) | 16.95 (16.27) | 32.84 (31.36) | 60.55 (57.43) | 92.0 / 95.0 / 102.6 | 0.550 / 0.557 / 0.590 | 13.13 / 24.89 / 42.92 |
| `online_rl` (`SAC`, shaped, 3 seeds) | 16.89 (15.87) | 31.66 (30.03) | 59.41 (55.90) | 92.2 / 97.4 / 103.0 | 0.587 / 0.594 / 0.632 | 12.96 / 23.31 / 42.27 |
| **`pid`** | **19.13 (17.78)** | **35.21 (32.45)** | **63.44 (59.71)** | 70.4 / 81.9 / 93.0 | 0.302 / 0.417 / 0.531 | **17.84 / 30.42 / 49.08** |

*RL rows show campaign-level means/IQMs after averaging each method's 3 seeds per campaign. `cpa_violation_rate` uses exact float means (not `bool`-cast) matching episode-level violation rates to `<1e-12`. Seed-level means/SDs/bootstrap CIs are reported separately in `results/final_test/rl_seed_level_summary.csv`.*

---

## 2. State Ablation — Medium / Shaped Only (Separate from Main Results)

| Method | Full State (11 feat.) | No-Budget Features (8 feat.) | Paired Δ (No-Budget − Full) | Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: |
| `online_rl` (`SAC`) | 31.66 ± 0.38 | 16.81 ± 0.75 | **−14.86** [−16.48, −13.25] | `2.04e-31` |
| `offline_rl` (`CQL`) | 27.37 ± 0.23 | 27.17 ± 0.17 | −0.20 [−0.36, −0.05] | `0.013` |

---

## 3. Core Scientific Findings
1. **PID pacing outperformed every RL and non-RL method** on total conversions and AuctionNet score at all three budgets (paired Wilcoxon `p ≤ 1.5e-4` low, `p ≤ 1.1e-5` medium, `p ≤ 1.6e-4` high).
2. **Online RL (`SAC`, 200,000 steps/run) ranked second on conversion volume** on medium/high budgets, beating `lp_pacing` (`+2.55` conv on medium, `p = 0.013`; `+5.87` on high, `p = 3.4e-10`), `value_proportional`, `contextual_bandit`, `offline_rl`, and `fixed`. However, `SAC` had higher CPA violation rates (`0.550–0.632`) than `pid`, `lp_pacing`, and `CQL`.
3. **Shaped reward did not outperform raw reward** for `SAC` on conversions (low 16.89 vs 16.95, medium 31.66 vs 32.84, high 59.41 vs 60.55).
4. **Offline RL (`CQL`, 5,000 steps/run) was the most CPA-efficient method** across all budgets (`66.5–73.9` aggregate CPA; `0.142–0.233` CPA violation rate), beating `SAC` on official AuctionNet score on low (`15.50` vs `13.13`) and medium (`27.22` vs `24.89`), while under-utilizing high budgets (`0.59–0.60`).
5. **Budget features are critical for online RL (`SAC`: −14.86 conv when removed),** whereas conservative `CQL` barely shifted (−0.20 conv) because it remained close to the budget-agnostic value-proportional behavior policy.

## 4. Limitations & Training-Budget Difference
- **Training steps mismatch (SAC vs. CQL):** `online_rl` (**SAC**) trained for **200,000 timesteps per run**, whereas `offline_rl` (**CQL**) trained for **5,000 steps per run** (CUDA deadline horizon) on a single `value-proportional (coef = 1.0)` behavior policy. Do not treat CQL as compute-matched to SAC.
- **3 seeds (`0, 1, 2`)** reduce statistical power (mentor-approved revised scope).
- **State ablation applies only to `medium / shaped`.**
- **Replay simulator:** fixed logged competitor prices, ignored slot exposure, no monetary revenue/ROAS data (CPA and official `score` reported instead).
