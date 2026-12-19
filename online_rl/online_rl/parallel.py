"""Independent training processes: one experiment per GPU (or CPU). No model is shared between processes.

Worker:    python online_rl/parallel.py <job.json>
Scheduler: run_jobs(...) from the notebook.

Each job starts a new Python interpreter (subprocess, not a forked copy of the notebook), with
CUDA_VISIBLE_DEVICES set to one GPU, so CUDA is initialised only inside that process. Each job writes
only to its own run folder and its own log file; the scheduler alone writes progress.json.
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd


def worker(job_path):
    with open(job_path) as f:
        job = json.load(f)
    sys.path.insert(0, job["khaled_code"])
    sys.path.insert(0, job["root"])
    import torch
    torch.set_num_threads(job["threads"])
    from environment.auction_env import load_json
    from online_rl.rl_utils import run_dir_for, run_experiment, train_run

    config = load_json(job["config"])
    if job["evaluate"]:
        record = run_experiment(config, job["base_dir"], job["name"], job["identity"], job["device"])
    else:
        run_dir = run_dir_for(job["base_dir"], job["name"], job["identity"])
        model, record = train_run(config, job["identity"], run_dir, job["device"])
    print("finished", job["name"], record.get("status"), round(record.get("train_seconds", 0.0)), "s", flush=True)


def monitor_steps(run_dir):
    path = os.path.join(run_dir, "train.monitor.csv")
    if not os.path.exists(path):
        return 0
    try:
        return int(pd.read_csv(path, skiprows=1, on_bad_lines="skip")["l"].sum())
    except Exception:
        return 0


def launch(job, job_dir, gpu, threads):
    os.makedirs(job_dir, exist_ok=True)
    job = dict(job, threads=threads, device="cpu" if gpu is None else "cuda")
    job_path = os.path.join(job_dir, job["name"] + ".json")
    with open(job_path, "w") as f:
        json.dump(job, f)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    log = open(os.path.join(job_dir, job["name"] + ".log"), "a")
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), job_path], env=env,
                            stdout=log, stderr=subprocess.STDOUT, cwd=job["root"])
    return proc, log


def run_jobs(jobs, slots, job_dir, threads, total, done_before, is_complete, after_finish=None,
             progress_path=None, poll=30, report_every=300, stop_after_hours=None):
    pending = list(jobs)
    running = {}
    done = done_before
    failed = []
    start = time.time()
    last_report = 0.0
    try:
        while pending or running:
            hours = (time.time() - start) / 3600
            for slot in slots:
                if slot not in running and pending and (stop_after_hours is None or hours < stop_after_hours):
                    job = pending.pop(0)
                    proc, log = launch(job, job_dir, slot, threads)
                    running[slot] = {"job": job, "proc": proc, "log": log, "start": time.time(),
                                     "steps0": monitor_steps(job["run_dir"])}
                    print("started", job["name"], "on", "CPU" if slot is None else "GPU {}".format(slot), flush=True)
            if not running:
                break
            time.sleep(poll)
            for slot in list(running):
                item = running[slot]
                code = item["proc"].poll()
                if code is None:
                    continue
                item["log"].close()
                name = item["job"]["name"]
                minutes = (time.time() - item["start"]) / 60
                if is_complete(item["job"]):
                    done += 1
                    print("completed", name, "| minutes:", round(minutes, 1), "| done:", done, "/", total, flush=True)
                else:
                    failed.append(name)
                    print("NOT completed", name, "| exit code:", code, "| see log in", job_dir, flush=True)
                del running[slot]
                if after_finish is not None:
                    after_finish()
            if time.time() - last_report >= report_every or not running:
                last_report = time.time()
                report(running, pending, done, total, failed, start, progress_path)
    finally:
        for item in running.values():
            item["proc"].terminate()
            try:
                item["proc"].wait(timeout=60)
            except subprocess.TimeoutExpired:
                item["proc"].kill()
            item["log"].close()
            print("stopped", item["job"]["name"], "(resumes from its last checkpoint next time)", flush=True)
    if pending:
        print("Not started (time limit):", [j["name"] for j in pending])
    return done, failed, [j["name"] for j in pending]


def report(running, pending, done, total, failed, start, progress_path):
    rows = []
    speed_sum = 0.0
    remaining = sum(j["identity"]["timesteps"] for j in pending)
    for slot, item in running.items():
        steps = monitor_steps(item["job"]["run_dir"])
        elapsed = time.time() - item["start"]
        speed = (steps - item["steps0"]) / elapsed if elapsed > 0 else 0.0
        speed_sum += speed
        remaining += max(0, item["job"]["identity"]["timesteps"] - steps)
        rows.append({"run": item["job"]["name"], "gpu": slot, "timestep": steps,
                     "steps_per_second": round(speed, 1), "elapsed_minutes": round(elapsed / 60, 1)})
    eta = remaining / speed_sum / 3600 if speed_sum > 0 else None
    print("--- done {}/{} | running {} | pending {} | failed {} | session {:.1f} h | ETA {}".format(
        done, total, len(running), len(pending), len(failed), (time.time() - start) / 3600,
        "{:.1f} h".format(eta) if eta is not None else "unknown"), flush=True)
    for row in rows:
        print("   ", row, flush=True)
    if progress_path is not None:
        state = {"done": done, "total": total, "running": rows, "pending": [j["name"] for j in pending],
                 "failed": failed, "eta_hours": eta, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(progress_path + ".tmp", "w") as f:
            json.dump(state, f, indent=2)
        os.replace(progress_path + ".tmp", progress_path)


if __name__ == "__main__":
    worker(sys.argv[1])
