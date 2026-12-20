# Offline RL

Validate logged transitions, select an offline method after pilot, train models and run reward/state ablations. Low-data experiments are an extension.

## Runnable notebooks

- Kaggle: `offline_rl/kaggle_full_matrix.ipynb`
- Colab: `offline_rl/colab_full_matrix.ipynb`

Both notebooks use Khaled's full-study handoff, freeze the validation-tuned CQL hyperparameters, generate the 12 transition variants, and run the 21-run matrix without loading test periods 16–19.

The deadline matrix uses 5,000 CQL updates per run. Set `RUN_FULL_MATRIX=True` and `RUN_TUNING=False`; use `cuda:0` on a GPU session. The runner is resumable and prints live step/run/ETA progress.
