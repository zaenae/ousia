"""Every run in the study, and a small scheduler that keeps both kaggle gpus busy.

phase 1  baseline + short learning-rate sweep (800 docs, scored on val)
phase 2  best lr per (method, adapter), 3 seeds, full epoch, scored on all splits
phase 3  format-reward control at the best grpo lr, 3 seeds

finished runs (folders with result.json) are skipped, so a new session picks up where the last one stopped.

python experiments.py --dry          # print the plan
python experiments.py --hours 11     # run, stop launching new jobs after 11h
"""
import argparse
import json
import os
import subprocess
import sys
import time

ADAPTERS = ["tiny-u13-tied", "tiny-u13", "lora-r1", "lora-r64"]
LRS = {  # tiny adapters move along the top singular directions and need much bigger steps
    "tiny-u13-tied": [1e-4, 1e-3, 1e-2],
    "tiny-u13": [1e-4, 1e-3, 1e-2],
    "lora-r1": [1e-6, 1e-5, 1e-4],
    "lora-r64": [1e-6, 1e-5, 1e-4],
}
SEEDS = [0, 1, 2]
CONTROL_ADAPTERS = ["tiny-u13-tied", "lora-r64"]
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


def todo(running):
    jobs = sweep_jobs() + main_jobs()
    return [j for j in jobs if not done(j[0], j[1]) and j[1] not in running]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--extra", default="", help="extra flags for every train.py call")
    args = p.parse_args()

    if args.dry:
        for folder, name, _ in sweep_jobs() + main_jobs():
            print("done " if done(folder, name) else "todo ", name)
        print("main runs appear once the sweep for that method/adapter is finished")
        return

    os.makedirs("results/logs", exist_ok=True)
    start = time.time()
    free = args.gpus.split(",")
    running = {}  # name -> (process, gpu)
    tried = set()  # a failed run is not retried in the same session
    while True:
        for name, (proc, gpu) in list(running.items()):
            if proc.poll() is not None:
                print(f"[{(time.time() - start) / 3600:.2f}h] finished {name} (exit {proc.returncode})", flush=True)
                free.append(gpu)
                del running[name]
        left = todo(running)
        out_of_time = time.time() - start > args.hours * 3600
        left = [j for j in left if j[1] not in tried]
        if not running and (not left or out_of_time):
            break
        while free and left and not out_of_time:
            folder, name, job_args = left.pop(0)
            tried.add(name)
            gpu = free.pop(0)
            log = open(os.path.join("results/logs", name + ".txt"), "w")
            cmd = [sys.executable, "train.py"] + job_args + args.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), gpu)
            print(f"[{(time.time() - start) / 3600:.2f}h] gpu {gpu}: {name}", flush=True)
        time.sleep(20)
    print("left for the next session:", len(todo({})))


if __name__ == "__main__":
    main()
