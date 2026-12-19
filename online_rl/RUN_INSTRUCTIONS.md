# Online RL: run instructions (revised scope, 21 runs)

Status: notebook and helper files cleaned; executable Python statements and configuration values preserved. Static syntax and notebook validation passed. Kaggle restore and short parallel benchmark verified in the included executed notebook; the 21 final experiments and held-out evaluation remain unverified/pending in this snapshot. Cell numbers below are zero-based notebook indices; use section headings and printed messages to locate them in Kaggle.

## Inputs to attach

Keep:
- Khaled's patched full-study output (the one with `env_version` 2026-12-18). Only one Khaled output.

Upload / replace:
- `RL_Nadeen_Optimized.zip` as a dataset (Kaggle extracts it). Remove the older `RL_Nadeen_Final` / `rl-nadeen-patched-v2` input, to avoid loading the wrong code.
- Exactly one Online RL backup: at the start, `nadeen_patched_pilot_backup (1).zip` (as a dataset, extracted or not). Later, the newest
  `nadeen_online_rl_backup.zip` or the output of the previous notebook version. Never attach two backups (or set `RESTORE_DIR`).

Accelerator: GPU T4 x2. Internet: on (pip installs stable-baselines3 if missing).

## First session: restore and check (no training)

1. Import `02_online_rl.ipynb`. Before running, set all `RUN_*` flags to False (the executed snapshot has RUN_BENCHMARK = True), `RESTORE_FROM_INPUT = True`, `SCOPE = "revised"`.
2. Run All. It runs setup, reward tests, Khaled validation, the "Restore outputs" cells (65-69) and status checks only.
3. Verify that nothing completed will be repeated:
   - cell 69: "Finished runs on disk" at least 22 (more if smoke and old benchmark models are counted);
   - cell 81: pilot `done: 4`; cell 96: `done: 12`; cell 102: `done: 6`;
   - cell 107: "Using the frozen configuration." (the frozen file and the recomputed tuning fingerprint match);
   - "Main runs: 18", "State ablation runs: 3 | soft-budget runs: 0", "Required runs: 21 | still to train: 21".
   If any count is lower, stop: the backup was not restored completely.

## Benchmark (about 5-10 minutes, not part of the experiments)

4. Set `RUN_BENCHMARK = True`, run the notebook again (or cell 16 and the Benchmark cells 126-127). It trains 6,000-step runs in
   `benchmark_parallel/`: one CPU process, one GPU process, two GPU processes. Cell 127 prints the throughputs and the
   recommended `TRAIN_GPUS` (two GPUs only if aggregate throughput is at least 1.2 x one GPU). Check that all benchmark workers completed successfully (1 CPU, 1 single-GPU, 2 dual-GPU when available), with no NOT completed messages, before using the reported throughput; the original benchmark computes speed even if a worker failed. Set `RUN_BENCHMARK = False` afterwards.

## Training the 21 runs

5. Settings: `RUN_MAIN = True`, `RUN_ABLATIONS = True`, `TRAIN_GPUS` from the benchmark (`[0, 1]` or `[0]`), `STOP_LAUNCHING_AFTER_HOURS = 10.0`.
6. Preferred: Save Version -> "Save & Run All (Commit)". The background run trains in independent processes (one per GPU), stops
   starting new runs after 10 hours to leave a buffer before Kaggle's session limit (already-running jobs can overrun it), and writes
   `/kaggle/working/nadeen_online_rl_backup.zip` after every finished run. Interactive Run All is another option; download backups before the session ends.
7. Progress (cell 132 output and `outputs/full/online_rl/progress.json`), every 5 minutes: done x/21, running runs with GPU,
   timestep, steps/s and elapsed minutes, failed runs, and ETA from measured speed. Worker logs: `outputs/full/online_rl/jobs/<run>.log`.
8. Next session: attach the output of the finished version (or the downloaded `nadeen_online_rl_backup.zip`) as the only backup,
   remove the older backup, and Save & Run All again with the same settings. Finished runs are skipped; interrupted runs resume
   from their last checkpoint (every 20,000 steps, SAC replay buffer included).

## Test evaluation (after all 21 runs)

9. After mentor confirmation of the revised scope: `REVISED_SCOPE_CONFIRMED = True`, `RUN_TEST_EVALUATION = True`, `RUN_MAIN = False`,
   `RUN_ABLATIONS = False`, then run. Cell 160 must print "Test gate open: True"; otherwise it lists what is missing and nothing is evaluated.
10. Results: `outputs/full/online_rl/evaluation/` (per-seed tables, per-episode test results, state-ablation comparison), run folders
    (`episodes.csv`, `train.monitor.csv`, `final_model.zip`, `record.json`). The last cell writes the final backup.

## Backups: local vs external

- Local (lost when the session ends): everything in `/kaggle/working`, including `nadeen_online_rl_backup.zip`.
- External (survives): the output of a saved notebook version, a downloaded backup zip, or a backup uploaded as a dataset.
  Interactive sessions: download the backup or Save Version before closing.

## Notes and limitations

- Revised scope: 3 seeds instead of 5 and no soft-budget runs. Seed-level means and standard deviations rest on 3 values, so
  differences between rewards, budgets and states are less certain. Needs mentor confirmation; the original 54-run design stays
  available with `SCOPE = "original"` (same identities for shared runs).
- State ablation now uses the shaped reward (medium budget, seeds 0-2). Its full-state comparison is the matching main runs.
- Seeds 0, 1, 2 are assumed to match Yasmin's Offline RL seeds. Confirm with her.
- Two processes share the CPU; the environment step runs on the CPU, so two GPUs may not double throughput. Use the benchmark result.
- Resumed runs restore weights, optimizer, timestep count and the SAC replay buffer, but not the exact random-number and
  environment state, so a resumed run is not bit-identical to an uninterrupted one.
- Benchmark runs are in `benchmark_parallel/` and are never counted as experiments. The test set is used only in section 9.
