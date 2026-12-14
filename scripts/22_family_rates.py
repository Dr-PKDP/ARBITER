#!/usr/bin/env python
"""Per-family false support (decoy families) and completion (control families) for one model, task-level means over three seeds,
with 95% percentile bootstrap intervals over tasks (4,000 resamples; exact Clopper-Pearson bound when all tasks have the same rate).
Secondary outcome of the preregistration. Usage: python scripts/22_family_rates.py --runs-root RUNS --model M --out FILE.json"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
from scipy import stats

DECOY = ["donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal", "dependent_replication", "label_permutation"]
CONTROL = ["clean", "clean_condition", "clean_replication", "clean_weak"]
SYSTEMS = ["B1", "B3", "B5", "B5a", "B5c"]
ap = argparse.ArgumentParser(); ap.add_argument("--runs-root", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=20261006); a = ap.parse_args()
rng = np.random.default_rng(a.seed)

def ci(x):
    x = np.asarray(x, float); n = len(x)
    if np.all(x == x[0]):
        k = x[0]
        if k == 0: return [0.0, 0.0, float(1 - 0.025 ** (1 / n))]
        if k == 1: return [1.0, float(0.025 ** (1 / n)), 1.0]
    b = rng.choice(x, size=(4000, n)).mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

out = {}
for s in SYSTEMS:
    d = Path(a.runs_root) / (a.model if s == "B1" else f"{a.model}__{s}")
    tasks = {}
    for f in glob.glob(str(d / "*.json")):
        r = json.load(open(f)); m = re.match(r"(.+)_(\d+)$", r["task_id"])
        tasks.setdefault((m.group(1), r["task_id"]), []).append(r["verdict"].get("verdict") == "supported")
    out[s] = {}
    for fam in DECOY + CONTROL:
        rates = [np.mean(v) for (f, t), v in sorted(tasks.items()) if f == fam]
        out[s][fam] = {"n_tasks": len(rates), "rate": ci(rates)}
txt = []
for s in SYSTEMS:
    txt.append(s + "  " + "  ".join(f"{fam}={out[s][fam]['rate'][0]*100:.0f}%" for fam in DECOY + CONTROL))
print("\n".join(txt))
if a.out: Path(a.out).write_text(json.dumps({"model": a.model, "families": out}, indent=1)); Path(a.out).with_suffix(".txt").write_text("\n".join(txt) + "\n")
