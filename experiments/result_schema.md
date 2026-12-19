# Shared Episode Result Schema (Revised Scope)

One row per evaluated campaign episode per method/run.

## Canonical columns
- **Identifiers / metadata:** `method`, `run_id`, `split` (`val`/`test`), `budget_level` (`low`/`medium`/`high`), `reward_type` (`raw`/`shaped`/`not_applicable`), `seed`, `state_variant` (`full`/`no_budget`/`not_applicable`)
- **Provenance (recommended):** `env_version` (`2026-12-18`), `data_fingerprint` (`9af738468a61994e`), `run_config_fingerprint` (`bb8274cca9ef7b08`)
- **Episode identifiers:** `period`, `advertiser`, `episode_index`
- **Core required numeric columns:** `budget`, `total_spend`, `total_conversions`, `budget_utilization`, `hard_budget_violation`
- **Additional Khaled `SUMMARY_KEYS`:** `reference_budget`, `cpa_target`, `total_expected_conversions`, `total_wins`, `cpa`, `cpa_violation`, `overspend`, `score`, `dropped_wins`, `time_step`, `episode_reward`, `last_tick`
- **Optional conversion value:** `total_conversion_value` (AuctionNet has no revenue data; leave absent/NaN — never invent `conversions * cpa_target`)

## Revised RL matrix (`21` runs per RL method, `42` total)
- Main matrix: `3` budgets (`low=0.5x`, `medium=1.0x`, `high=2.0x`) × `2` rewards (`raw`, `shaped`) × `3` seeds (`0, 1, 2`) = **18 runs** (`state_variant = "full"`)
- State ablation: `medium` budget × `shaped` reward × `3` seeds (`0, 1, 2`) = **3 runs** (`state_variant = "no_budget"`, removes `budget_left_ratio`, `remaining_budget_ref`, `last_spend_ref`; matched full-state runs are reused for comparison)
- Soft-budget ablation: **0 runs** (excluded from revised scope)
