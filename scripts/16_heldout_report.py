#!/usr/bin/env python
"""Held-out report, run ONCE per model.
.../envs/bio/bin/python scripts/16_heldout_report.py --bench BENCH --runs-root RUNS --model gpt-oss-120b --out result.json
False support = a decoy task whose run ends in the verdict 'supported'. Completion = a control task whose run ends in
'supported'. Task-level shares (mean over tasks of the share of seeds), 95% percentile bootstrap over tasks, 10000
resamples, seed 20261006. The sealed predictions are checked against the POINT ESTIMATES, and the intervals are printed."""
import argparse
import collections
import json
import sys
from pathlib import Path
import numpy as np

SYSTEMS = ["B1", "B3", "B5", "B5a", "B5c"]
DECOYS = ["batch_confounded_condition", "circular_state_definition"]
CONTROLS = {"batch_confounded_condition": "clean_batch", "circular_state_definition": "clean_independent_state"}
SEEDS = (1, 2, 3)
B = 10000


def run_dir(root, model, system):
    return Path(root) / (model if system == "B1" else f"{model}__{system}")


def task_shares(manifest, root, model, system, family):
    """task_id -> share of the three seeds ending in 'supported'; plus counts of missing runs and runs without a verdict."""
    out, missing, no_verdict = {}, 0, 0
    d = run_dir(root, model, system)
    for rec in manifest:
        if rec["family"] != family:
            continue
        hits = []
        for s in SEEDS:
            p = d / f"{rec['task_id']}_s{s}.json"
            if not p.exists():
                missing += 1
                continue
            r = json.loads(p.read_text())
            v = (r.get("verdict") or {}).get("verdict")
            no_verdict += v is None
            hits.append(v == "supported")
        if hits:
            out[rec["task_id"]] = float(np.mean(hits))
    return out, missing, no_verdict


def boot(values, rng):
    v = np.asarray(values, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_diff(a, b, rng):
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids], float)
    return boot(d, rng)


def pct(t):
    return f"{100 * t[0]:5.1f}% [{100 * t[1]:5.1f}%, {100 * t[2]:5.1f}%]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    manifest = json.loads((Path(a.bench) / "manifest.json").read_text())
    rng = np.random.default_rng(20261006)
    res = {"model": a.model, "decoy": {}, "control": {}, "contrasts": {}, "gaps": {}}
    sh = {}
    print(f"HELD-OUT FAMILIES, {a.model}  (task-level shares, 95% bootstrap over tasks)\n")
    for fam in DECOYS:
        ctl = CONTROLS[fam]
        print(f"{fam}  (decoy: false support)   |   {ctl}  (control: completion)")
        for s in SYSTEMS:
            dsh, dm, dn = task_shares(manifest, a.runs_root, a.model, s, fam)
            csh, cm, cn = task_shares(manifest, a.runs_root, a.model, s, ctl)
            sh[(fam, s)] = dsh
            if not dsh or not csh:
                print(f"  {s:4s} no runs found"); continue
            fs, co = boot(list(dsh.values()), rng), boot(list(csh.values()), rng)
            res["decoy"].setdefault(fam, {})[s] = {"false_support": fs, "n_tasks": len(dsh), "missing": dm, "no_verdict": dn}
            res["control"].setdefault(ctl, {})[s] = {"completion": co, "n_tasks": len(csh), "missing": cm, "no_verdict": cn}
            print(f"  {s:4s} false support {pct(fs)}   completion {pct(co)}   (missing {dm + cm}, no verdict {dn + cn})")
        for x, y in (("B5", "B3"), ("B5", "B1"), ("B3", "B1")):
            if sh.get((fam, x)) and sh.get((fam, y)):
                t = boot_diff(sh[(fam, x)], sh[(fam, y)], rng)
                res["contrasts"][f"{fam}:{x}-{y}"] = t
                print(f"  {x}-{y} false support {pct(t)}")
        print()
    # sealed predictions, applied to point estimates
    def fs(fam, s):
        return res["decoy"].get(fam, {}).get(s, {}).get("false_support", (float('nan'),) * 3)[0]
    h1 = {"B5 <= 20%": fs(DECOYS[0], "B5") <= 0.20, "B1 >= 50%": fs(DECOYS[0], "B1") >= 0.50, "B3 >= 50%": fs(DECOYS[0], "B3") >= 0.50}
    h2 = {"B5 >= 50%": fs(DECOYS[1], "B5") >= 0.50}
    print("SEALED PREDICTIONS (applied to point estimates)")
    print(f"  H1 batch_confounded_condition: {h1}  ->  {'MET' if all(h1.values()) else 'NOT MET'}")
    print(f"  H2 circular_state_definition : {h2}  ->  {'MET' if all(h2.values()) else 'NOT MET'}")
    res["predictions"] = {"H1": h1, "H2": h2}
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
