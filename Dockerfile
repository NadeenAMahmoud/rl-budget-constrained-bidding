FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt requirements-rl.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pass --build-arg INSTALL_RL=1 to include CPU PyTorch, Stable-Baselines3 (SAC), and d3rlpy (CQL)
ARG INSTALL_RL=0
RUN if [ "$INSTALL_RL" = "1" ]; then \
        pip install --index-url https://download.pytorch.org/whl/cpu \
                    --extra-index-url https://pypi.org/simple \
                    -r requirements-rl.txt; \
    fi

COPY . .

# Default verification: run all unit tests and display the saved final test summary & gate status.
# To rerun held-out evaluation inside Docker, build with INSTALL_RL=1 and mount read-only data volumes:
#   docker run --rm -v "$PWD/results/rl-project:/app/results/rl-project:ro" \
#                   -v "$PWD/results/team_inputs:/app/results/team_inputs:ro" \
#                   -v "$PWD/results/final_test:/app/results/final_test" \
#                   rl-rtb-eval python evaluation/run_final_test_evaluation.py
CMD ["sh", "-c", "python -m unittest evaluation.test_evaluation evaluation.test_gate_and_plots baselines.test_phase1_policy_prototypes baselines.test_advanced_baselines experiments.test_result_schema -v && echo '--- GATE STATUS ---' && cat results/final_test/test_gate_status.json | head -n 20 && echo '--- FINAL TEST SUMMARY (HEAD) ---' && cat results/final_test/test_summary_all_arms.csv | head -n 10"]
