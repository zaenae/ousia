"""Every run in the study, and a small scheduler that keeps both kaggle gpus busy.

phase 1  baseline + short learning-rate sweep (800 docs, scored on val)
phase 2  best lr per (method, adapter), 3 seeds, full epoch, scored on all splits
phase 3  format-reward control (dropped for 3b, see CONTROL_ADAPTERS)

finished runs (folders with result.json) are skipped and stopped runs resume from their last save,
so a new session picks up where the last one stopped.

python experiments.py --dry          # print the plan
python experiments.py --hours 10     # run for 10h, unfinished runs resume next session
"""
import argparse
import json
import os
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTERS = ["tiny-u13-tied", "tiny-u13", "lora-r1", "lora-r64"]
LRS = {  # tiny adapters move along the top singular directions and need much bigger steps
    "tiny-u13-tied": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1],   # 3e-2, 1e-1 added: 1e-2 won at the edge
    "tiny-u13": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1],
    "lora-r1": [1e-6, 1e-5, 1e-4, 3e-4, 1e-3],   # 3e-4, 1e-3 added: 1e-4 won at the edge
    "lora-r64": [1e-6, 1e-5, 1e-4, 3e-4, 1e-3],
}
SEEDS = [0, 1, 2]
# dropped: the untrained 3b model is already ~99% clean json, so a format-only reward is ~1 for every
# sample and the group advantage is zero, the runs could not learn anything
CONTROL_ADAPTERS = []
SWEEP = ["--train-docs", "800", "--eval-splits", "val", "--out", "results/sweep"]
MAIN = ["--out", "results/main"]


def run_name(method, adapter, lr, seed, reward="full"):
    tag = "-formatreward" if reward == "format" else ""
    return f"{method}{tag}_{adapter}_lr{lr:g}_s{seed}"


def done(folder, name):
    return os.path.exists(os.path.join(folder, name, "result.json"))


def sweep_jobs():
    jobs = [("results/main", "none_baseline", ["--method", "none", "--name", "none_baseline"] + MAIN)]
    for method in ["grpo", "sft"]:
        for adapter in ADAPTERS:
            for lr in LRS[adapter]:
                name = run_name(method, adapter, lr, 0)
                args = ["--method", method, "--adapter", adapter, "--lr", str(lr), "--seed", "0"] + SWEEP
                jobs.append(("results/sweep", name, args))
    return jobs


def best_lr(method, adapter):
    # pick on the validation split only, never on test
    scores = {}
    for lr in LRS[adapter]:
        path = os.path.join("results/sweep", run_name(method, adapter, lr, 0), "result.json")
        if os.path.exists(path):
            with open(path) as f:
                scores[lr] = json.load(f)["eval"]["val"]["strict"]
    if len(scores) < len(LRS[adapter]):
        return None
    return max(scores, key=scores.get)


def main_jobs():
    jobs = []
    for method in ["grpo", "sft"]:
        for adapter in ADAPTERS:
            lr = best_lr(method, adapter)
            if lr is None:
                continue
            for seed in SEEDS:
                args = ["--method", method, "--adapter", adapter, "--lr", str(lr), "--seed", str(seed)] + MAIN
                jobs.append(("results/main", run_name(method, adapter, lr, seed), args))
    for adapter in CONTROL_ADAPTERS:
        lr = best_lr("grpo", adapter)
        if lr is None:
            continue
        for seed in SEEDS:
            args = ["--method", "grpo", "--reward", "format", "--adapter", adapter, "--lr", str(lr),
                    "--seed", str(seed)] + MAIN
            jobs.append(("results/main", run_name("grpo", adapter, lr, seed, "format"), args))
    return jobs


def key(job):
    # sweep and main runs can share a name (same lr, seed 0), so always key by folder too
    return os.path.basename(job[0]) + "__" + job[1]


def todo(running):
    jobs = sweep_jobs() + main_jobs()
    return [j for j in jobs if not done(j[0], j[1]) and key(j) not in running]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--hours", type=float, default=10.0, help="stop after this long, unfinished runs save and resume next session")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--extra", default="", help="extra flags for every train.py call")
    args = p.parse_args()

    if args.dry:
        for job in sweep_jobs() + main_jobs():
            print("done " if done(job[0], job[1]) else "todo ", key(job))
        print("main runs appear once the sweep for that method/adapter is finished")
        return

    os.makedirs("results/logs", exist_ok=True)
    # get the data and the model weights once, before two runs race to make them
    from data import SPLITS, load_split
    from huggingface_hub import snapshot_download
    for split in SPLITS:
        load_split(split)
    snapshot_download(MODEL)
    start = time.time()
    failed = []
    free = args.gpus.split(",")
    running = {}  # key -> (process, gpu)
    tried = set()  # a failed run is not retried in the same session
    while True:
        for name, (proc, gpu) in list(running.items()):
            if proc.poll() is not None:
                print(f"[{(time.time() - start) / 3600:.2f}h] finished {name} (exit {proc.returncode})", flush=True)
                if proc.returncode != 0:
                    failed.append(name)
                free.append(gpu)
                del running[name]
        left = [j for j in todo(running) if key(j) not in tried]
        hours_left = args.hours - (time.time() - start) / 3600
        if hours_left <= 0:
            # runs save and exit after their current step, then resume next session
            for name, (proc, gpu) in running.items():
                proc.terminate()
                print(f"time is up, stopping {name}", flush=True)
            for proc, _ in running.values():
                try:
                    proc.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    proc.kill()
            break
        if not running and not left:
            break
        # no point loading a model for the last 15 minutes
        while free and left and hours_left > 0.25:
            job = left.pop(0)
            name, job_args = key(job), job[2]
            tried.add(name)
            gpu = free.pop(0)
            log = open(os.path.join("results/logs", name + ".txt"), "a")
            cmd = [sys.executable, "train.py"] + job_args + args.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), gpu)
            print(f"[{(time.time() - start) / 3600:.2f}h] gpu {gpu}: {name}", flush=True)
        time.sleep(20)
    print("left for the next session:", len(todo({})))
    for name in failed:
        # show the end of each crash so it can be fixed before the next session
        with open(os.path.join("results/logs", name + ".txt")) as f:
            print(f"\n--- {name} failed ---\n" + "".join(f.readlines()[-15:]))


if __name__ == "__main__":
    main()
