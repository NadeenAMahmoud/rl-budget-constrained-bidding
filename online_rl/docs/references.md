# References used (Khaled and Nadeen components)

## AuctionNet (official repository, https://github.com/alimama-tech/AuctionNet, main branch, read December 2026)

- `README.md`: benchmark parts, quickstart, Python 3.9.12 environment.
- `pre_generated_dataset/readme_dataset.md`: download links, 18-column schema, 21 periods x 48 steps x 48 advertisers.
- `strategy_train_env/README_strategy_train.md`: data folder layout (`data/traffic/period-*.csv`).
- `strategy_train_env/bidding_train_env/offline_eval/offline_env.py`: replay auction rule (win if bid >= leastWinningCost, conversion from Normal(pValue, sigma)).
- `strategy_train_env/run/run_evaluate.py`: over-cost handling, min remaining budget, official score.
- `simul_bidding_env/Environment/BiddingEnv.py`: 3 slots, GSP prices, slot exposure 1.0/0.8/0.6, reserve price.
- `simul_bidding_env/Tracker/PlayerAnalysis.py`: `_get_score_neurips` (score = conversions x min(1, (CPA target / CPA)^2)).
- `simul_bidding_env/strategy/*.py`: official agents bid alpha x pValue; PID and Abid reference strategies.
- `config/test.gin`, `run/run_test.py`: reserve price 0.0001, min remaining budget 0.1, 48 ticks, 48 agents, cost = cost x isExposed.
- Observed while reading: the online simulator imports `einops` (not in `requirements.txt`) and `from collections import Iterable` (fails on Python 3.10+). Our code does not use the online simulator.
- Not established by the documentation (checked at runtime instead): archive sizes, the folder layout inside each zip, whether advertiser ids are 0-47, and whether CSV row order groups opportunities.
- Paper: Su et al., AuctionNet: A Novel Benchmark for Decision-Making in Large-Scale Games, NeurIPS 2024 Datasets and Benchmarks, https://arxiv.org/abs/2412.10798

## Libraries (APIs checked in the installed source code)

- Gymnasium 1.4.0: `gymnasium.Env.reset(seed, options)`, `step` 5-tuple, `np_random`, `spaces.Box`, `gymnasium.utils.env_checker.check_env(env, warn, skip_render_check, skip_close_check)`. Docs: https://gymnasium.farama.org/api/env/
- Stable-Baselines3 2.9.2 (requires torch>=2.8, gymnasium>=0.29.1,<2.0 per its package metadata): `PPO` and `SAC` constructor arguments, `BaseAlgorithm.load(path, env, device)`, `learn(total_timesteps, callback, reset_num_timesteps)` (adds `num_timesteps` when not resetting), `CheckpointCallback` file names `{prefix}_{steps}_steps.zip` and `{prefix}_replay_buffer_{steps}_steps.pkl`, `Monitor(env, filename, info_keywords, override_existing)`, `load_results`, `common.env_checker.check_env`, `set_env`, `load_replay_buffer`, `CallbackList`, `ConvertCallback` (function callbacks receive the collect-rollout locals, including `self`). Docs: https://stable-baselines3.readthedocs.io/
- NumPy (`np.random.Generator`, `np.savez`, `np.searchsorted`), pandas (`read_csv(engine="pyarrow", dtype, usecols)`, `groupby`), Matplotlib: standard APIs.

## Methods

- Schulman et al., Proximal Policy Optimization Algorithms, 2017, https://arxiv.org/abs/1707.06347
- Haarnoja et al., Soft Actor-Critic, 2018, https://arxiv.org/abs/1801.01290
- PID pacing reference used by AuctionNet: https://arxiv.org/abs/1603.01055

## Kaggle

- Storage: about 20 GB of `/kaggle/working` is saved with a notebook version; scratch space outside it is not saved (The Kaggle Book, ch. 4; https://www.kaggle.com/docs/notebooks). The official page could not be read as text here, so limits are checked at runtime with `shutil.disk_usage`.
- A limit on the number of saved output files is reported by secondary sources (about 500) but was not confirmed in official documentation; outputs are kept to few files per period and per run.
