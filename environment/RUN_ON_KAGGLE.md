# Run on Kaggle

Status: implementation revised and statically reviewed. Runtime verification and experiments remain pending.

## Files to upload

- Khaled: upload `RL_Khaled_Final.zip` as a Kaggle Dataset (or its extracted folder). Import `Khaled_All_in_One_Final.ipynb` as a notebook.
- Nadeen: upload `RL_Nadeen_Final.zip` as a Kaggle Dataset (or its extracted folder). Import `Nadeen_Online_RL_All_in_One_Final.ipynb`.

## Session settings

- CPU session is enough (default `DEVICE = "cpu"`). Internet: on (pip and the AuctionNet download).
- If your account offers file persistence for notebook sessions, turn it on so `/kaggle/working` survives between sessions; otherwise
  save a version before the session ends.
- Raw AuctionNet files go to `/kaggle/tmp` (not saved); processed data and results go to `/kaggle/working/rl-project/outputs/<mode>/`.

## Khaled notebook

1. Attach the Khaled dataset. Run sections 1 and 2 with the defaults (`MODE = "pilot"`, `ALLOW_DOWNLOAD = False`). Read the disk and RAM report.
2. Set `ALLOW_DOWNLOAD = True`, then Run All. The pilot downloads two archives (periods 7-8 and 9-10), one at a time.
   One period is extracted at a time; an archive is deleted only after all its needed periods are processed and verified
   (`DELETE_ARCHIVE_WHEN_DONE`). If `check_ram` stops the notebook, a whole period does not fit in RAM on this machine: use a
   larger machine. Rows are never sampled. Whether a full period fits in Kaggle RAM is not yet known (no run so far).
3. Section 5 stops if the environment tests fail or if the action bound is outside the allowed range. Fix before continuing.
4. For baselines set `RUN_BASELINE_TUNING = True` (validation only); after reviewing it, set `RUN_BASELINE_TEST = True`.
5. Save a version ("Save & Run All" or "Quick Save" after running). The output folder `outputs/<mode>/` is the handoff.
   Optional: `MAKE_HANDOFF_ZIP = True` also writes `khaled_handoff_<mode>.zip` (doubles the saved size).

## Nadeen notebook

1. Attach the Nadeen dataset and Khaled's saved notebook output (Add Input -> Notebook output) or the handoff zip.
2. Set `EXPECTED_MODE` to the same mode. With all `RUN_*` training switches off, Run All executes setup, reward tests,
   handoff validation and the reward analysis only.
3. Enable stages one at a time, rerunning the notebook each time:
   `RUN_SMOKE_TEST` -> `RUN_PILOT` (selects PPO or SAC, prints the compute estimate) -> `RUN_TUNING` (freezes the configuration
   when complete) -> `RUN_MAIN` -> `RUN_ABLATIONS` -> `RUN_TEST_EVALUATION`.
   The test gate (section 9) blocks test evaluation and lists what is missing until the configuration is frozen and all
   30 main runs and the required ablations (`required_ablations`) are finished with valid files.
4. Save a version after each long stage.

## Full study (after the pilot works)

- Khaled: start a new notebook version with `MODE = "full"`. Pilot and full outputs use separate folders and fingerprints and are never mixed.
  The full study needs 7 archives; processed data is about 0.4 GB per period (about 5 GB for 13 periods).
- Nadeen: attach the full-study handoff and set `EXPECTED_MODE = "full"`. Check the pilot's compute estimate first: it may need several sessions.

## Resuming

- Khaled: rerun the notebook. Periods with a valid manifest are skipped; the EDA period is downloaded again if the scratch files are gone.
- Nadeen: rerun with the same switches. Finished runs with the same configuration are skipped, interrupted runs resume from their last
  valid checkpoint (every `checkpoint_freq` steps), and failed runs are retried. A changed configuration gets new run folders.
  A checkpoint is used only if the model loads, its spaces match and, for SAC, its replay buffer loads with the expected size.
  Otherwise the run restarts from step 0 (its checkpoints and training log are deleted; `restarts` is counted in `record.json`).
- To restore earlier results in a new session without persistence, copy the saved output back to `/kaggle/working/rl-project/outputs/`
  before rerunning (for example from an attached earlier version).

## Patch: hard-budget float64 correction (environment version 2026-12-18)

Cause: `AuctionEnv.step()` chose the kept wins with a float32 running sum but charged a float32 pairwise sum, so a step
could be charged slightly more than the budget allowed (SAC seed 1, period 14, advertiser 25: 0.00047 above 4800).
Spending is now computed in float64 from one running total that is both compared with the cap and charged, and
`hard_budget_violation` is exact (`total_spend > budget`, no tolerance). Auction rules, observations, actions and rewards are unchanged.
`ENV_VERSION` changed, so every RL identity and the baseline selection fingerprint change; old results are not reused.

### Khaled (no download, no preprocessing)

1. Upload the new `RL_Khaled_Final.zip` as a new version of the Khaled code dataset.
2. New version of the Khaled notebook. Inputs: the code dataset and the output of the earlier full-study Khaled version
   (the one that holds `outputs/full/data/processed`). Remove any other Khaled outputs.
3. Controls (already set): `MODE = "full"`, `ALLOW_DOWNLOAD = False`, `RUN_EDA = False`, `RESTORE_PREVIOUS_OUTPUTS = True`,
   `RUN_BASELINE_TUNING = True`, `RUN_BASELINE_TEST = False`.
4. Run All. Expected: code copied from the newest environment version; earlier outputs restored (old handoff and code copy removed);
   all 13 periods reported "complete; skipped"; 26 environment tests; baseline tuning repeated; a new `khaled_handoff.json` with
   `env_version` 2026-12-18. If the restore cell stops, the earlier output is not attached or there is too little disk.
5. Save a version. The earlier version stays unchanged as the backup of the old results.

### Nadeen

1. Upload the new `RL_Nadeen_Final.zip` (the notebook and this guide changed; the Python modules did not). Inputs: the code dataset, the NEW Khaled output only
   (or set `KHALED_DIR`), and optionally `nadeen_pilot_backup.zip`.
2. Run with the defaults first: the handoff check must show `env_version` 2026-12-18.
3. Optional diagnostic: `REVALIDATE_BACKUP_PILOT = True` re-evaluates the 4 saved pilot models with the corrected environment and
   writes `pilot_revalidation_env_2026-12-18.csv` (old vs new validation conversions and hard-budget violations). It does not
   create run records and does not change the selection.
4. Set `RUN_PILOT = True` and run: the 4 pilot runs are retrained under the new fingerprints (about 23 minutes in total on the
   earlier CPU session: 190 + 115 + 540 + 525 s) and SAC or PPO is selected again from validation results.
5. Continue with `RUN_TUNING` as before. Keep `nadeen_pilot_backup.zip`; it is not overwritten.

### What must be repeated

| Item | Action | Reason |
|---|---|---|
| Downloads, preprocessing, manifests, action bound (12.5) | None | Data and preprocessing code unchanged; processed data is restored |
| Environment tests and checkers | Rerun (in the Khaled run) | Environment code changed; one regression test added |
| Baseline tuning (17,280 validation episodes) | Re-evaluate, no training | Episodes that hit the budget are charged differently; the old selection no longer matches the fingerprint |
| Baseline test evaluation | Not run yet | Unchanged plan |
| Reward unit tests | No change needed | `rewards.py` unchanged |
| Reward analysis on real episodes | Optional rerun | Rollouts near the budget change slightly |
| PPO vs SAC pilot (4 runs) | Retrain | Trained against the old environment; identities include the environment version |
| Tuning, main, ablations | Nothing to redo | Not started |
