"""Turn results/main into tables and plots.

For each setup, per-doc scores are averaged over seeds, then compared with the
untrained model on the same docs. The 95% intervals bootstrap over docs.

python analyze.py
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import FIELDS

SPLITS = ["test_seen", "test_unseen"]
METRICS = ["format", "skill", "strict"]
ORDER = ["tiny-u13-tied", "tiny-u13", "lora-r1", "lora-r64"]


def load_runs(folder="results/main"):
    runs = []
    for path in sorted(glob.glob(f"{folder}/*/result.json")):
        with open(path) as f:
            res = json.load(f)
        a = res["args"]
        setup = "baseline" if a["method"] == "none" else \
            f"{a['method']}{'-formatreward' if a.get('reward') == 'format' else ''} {a['adapter']}"
        per_doc = {}
        for split in SPLITS:
            with open(os.path.join(os.path.dirname(path), f"{split}.jsonl")) as f:
                per_doc[split] = [json.loads(line) for line in f]
        runs.append({"setup": setup, "adapter": a["adapter"], "params": res["trainable_params"],
                     "seed": a["seed"], "lr": a["lr"], "eval": res["eval"], "docs": per_doc})
    return runs


def doc_matrix(runs, split, metric):
    # rows = seeds, cols = docs, all runs see the docs in the same order
    return np.array([[d[metric] for d in r["docs"][split]] for r in runs], dtype=float)


def bootstrap(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[idx].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    runs = load_runs()
    groups = defaultdict(list)
    for r in runs:
        groups[r["setup"]].append(r)
    if "baseline" not in groups:
        raise SystemExit("no baseline run in results/main yet")
    base = groups.pop("baseline")[0]

    lines = ["# Results", "", "Mean over seeds. Δ is the change from the untrained model on the same docs, "
             "with a 95% bootstrap interval over docs. ± is the std across seeds.", ""]
    table = {}
    for split in SPLITS:
        lines += [f"## {split} ({len(base['docs'][split])} docs)", "",
                  "| setup | params | seeds | lr | " + " | ".join(METRICS) + " | Δ format | Δ skill |",
                  "|---|---|---|---|" + "---|" * (len(METRICS) + 2)]
        b = {m: base["eval"][split][m] for m in METRICS}
        lines.append(f"| untrained | 0 | 1 | - | " + " | ".join(f"{b[m]:.3f}" for m in METRICS) + " | - | - |")
        for setup in sorted(groups, key=lambda s: (s.split()[0], ORDER.index(s.split()[1]))):
            g = groups[setup]
            cells, deltas = [], []
            for m in METRICS:
                per_seed = [r["eval"][split][m] for r in g]
                cells.append(f"{np.mean(per_seed):.3f} ± {np.std(per_seed):.3f}")
            for m in ["format", "skill"]:
                diff = doc_matrix(g, split, m).mean(0) - doc_matrix([base], split, m)[0]
                lo, hi = bootstrap(diff)
                deltas.append(f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
                table[(split, setup, m)] = (diff.mean(), lo, hi)
            lines.append(f"| {setup} | {g[0]['params']:,} | {len(g)} | {g[0]['lr']:g} | "
                         + " | ".join(cells + deltas) + " |")
        lines.append("")

    # where does the skill gain come from: field by field on the unseen layouts
    lines += ["## per field, test_unseen", "", "| setup | " + " | ".join(FIELDS) + " |",
              "|---|" + "---|" * len(FIELDS)]
    lines.append("| untrained | " + " | ".join(f"{base['eval']['test_unseen']['per_field'][k]:.3f}" for k in FIELDS) + " |")
    for setup, g in sorted(groups.items()):
        vals = [np.mean([r["eval"]["test_unseen"]["per_field"][k] for r in g]) for k in FIELDS]
        lines.append(f"| {setup} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    os.makedirs("figures", exist_ok=True)
    with open("results/results.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: format gain vs skill gain, one point per setup
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, split in zip(axes, SPLITS):
        for setup in groups:
            fx, fl, fh = table[(split, setup, "format")]
            sx, sl, sh = table[(split, setup, "skill")]
            marker = "s" if setup.startswith("sft") else ("x" if "formatreward" in setup else "o")
            ax.errorbar(fx, sx, xerr=[[fx - fl], [fh - fx]], yerr=[[sx - sl], [sh - sx]], fmt=marker,
                        capsize=3, label=setup)
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(split)
        ax.set_xlabel("Δ format (strict json)")
    axes[0].set_ylabel("Δ skill (fields right, lenient)")
    axes[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig("figures/format_vs_skill.png", dpi=160)

    # figure: skill gain against trainable parameters
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for method, marker in [("grpo", "o"), ("sft", "s")]:
        pts = sorted((groups[s][0]["params"], table[("test_unseen", s, "skill")]) for s in groups
                     if s.split()[0] == method)
        if pts:
            xs = [p for p, _ in pts]
            ys = [t[0] for _, t in pts]
            err = [[t[0] - t[1] for _, t in pts], [t[2] - t[0] for _, t in pts]]
            ax.errorbar(xs, ys, yerr=err, fmt=marker + "-", capsize=3, label=method)
    ax.set_xscale("log")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("Δ skill on unseen layouts")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/skill_vs_params.png", dpi=160)


if __name__ == "__main__":
    main()
