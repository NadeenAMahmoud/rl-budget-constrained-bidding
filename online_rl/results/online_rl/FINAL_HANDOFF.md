# Final Online RL handoff

Source: successful Kaggle final evaluation, as supplied in the executed notebook and results archive. No training or evaluation was rerun while preparing this package.

- `evaluation/test_main_per_seed.csv`: 18 rows, one per trained main policy.
- `evaluation/test_main_episodes.csv`: 3,456 test rollouts (192 per main policy).
- `evaluation/test_state_ablation_per_seed.csv`: 3 reduced-state policies.
- `evaluation/test_state_ablation_episodes.csv`: 576 test rollouts extracted from the original ablation run episode files; columns aligned with the main episode table.
- `evaluation/test_state_ablation_comparison.csv`: 3 matching full-state and 3 reduced-state policies.
- `evaluation/test_main_across_seeds.csv`: original multi-row-header summary; prefer the per-seed table for analysis.
- `validation/final_training_per_seed.csv`: validation metrics extracted from the 21 final run records, not from the first unsaved training pass.
- `final_runs/`: original records, validation/test episode data and training-monitor CSVs for the 21 main/ablation runs. Model weights excluded.
- `figures/`: original figures exported by the executed notebook.

Use periods 16–19, seeds 0–2 and the shared budget definitions. Preserve the matched episode key (period, advertiser) and seed structure for uncertainty estimation; 4,032 rollouts are not 4,032 independent campaigns. CPA violations are distinct from hard-budget violations. Do not choose a reward or model using test results and then claim an unbiased test comparison. No cross-method significance or superiority is established in this package.

For GitHub: extract into the existing outer `online_rl/` module on `feature/online-rl`, replacing `02_online_rl.ipynb` and `README.md` and merging results into the existing `results/online_rl/` directory. Keep existing code/docs/requirements. Model archives and full backup ZIPs are intentionally excluded; retain the original Kaggle output and local/Drive backups separately.
