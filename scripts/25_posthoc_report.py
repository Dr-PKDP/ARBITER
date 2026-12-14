#!/usr/bin/env python
"""Report post hoc runs: false support over informative decoys (label_permutation excluded), completion over controls, verdict mix,
and task-level paired differences against reference systems, with percentile bootstrap intervals (4,000 resamples over tasks).
Usage: python scripts/25_posthoc_report.py --model M --new-runs DIR --ref-runs DIR --systems B1g B3g [--families ...] --out FILE.json
DIR/runs/<model>[__SYSTEM]/*.json  (the layout written by 24_run_posthoc.py and 05_run_b1.py)"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--new-runs", required=True); ap.add_argument("--ref-runs", required=True)
ap.add_argument("--systems", nargs="+", required=True); ap.add_argument("--ref-map", nargs="*", default=[], help="NEW=REF pairs, default B1g=B1 B3g=B3")
ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=20261006); a = ap.parse_args()
DEC = ["donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal", "dependent_replication"]
CTL = ["clean", "clean_condition", "clean_replication", "clean_weak"]
rng = np.random.default_rng(a.seed)
def load(root, system):
    d = Path(root) / "runs" / (a.model if system == "B1" else f"{a.model}__{system}"); t = {}
    for f in glob.glob(str(d / "*.json")):
        r = json.load(open(f)); fam = re.match(r"(.+)_\d+$", r["task_id"]).group(1)
        t.setdefault(r["task_id"], {"fam": fam, "v": []})["v"].append((r["verdict"] or {}).get("verdict") or "none")
    return t
def rates(t): return {k: np.mean([v == "supported" for v in x["v"]]) for k, x in t.items()}
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (4000, len(x))).mean(1); return [float(x.mean() * 100), float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)]
def diff(new, ref, ids):
    ids = [i for i in ids if i in new and i in ref]
    d = np.array([new[i] - ref[i] for i in ids]); b = rng.choice(d, (4000, len(d))).mean(1)
    return {"n_tasks": len(ids), "diff": float(d.mean() * 100), "lo": float(np.percentile(b, 2.5) * 100), "hi": float(np.percentile(b, 97.5) * 100)}
refmap = dict(p.split("=") for p in a.ref_map) or {"B1g": "B1", "B3g": "B3"}
out = {}
for s in a.systems:
    t = load(a.new_runs, s); r = rates(t)
    dec = [k for k, x in t.items() if x["fam"] in DEC]; ctl = [k for k, x in t.items() if x["fam"] in CTL]
    mix = {}
    for k, x in t.items():
        for v in x["v"]: mix.setdefault(x["fam"], {}).setdefault(v, 0); mix[x["fam"]][v] += 1
    o = {"n_tasks": len(t), "verdict_mix": mix}
    if dec: o["false_support_pct"] = ci([r[k] for k in dec])
    if ctl: o["completion_pct"] = ci([r[k] for k in ctl])
    if s in refmap:
        ref = rates(load(a.ref_runs, refmap[s]))
        if dec: o["false_support_diff_vs_" + refmap[s]] = diff(r, ref, dec)
        if ctl: o["completion_diff_vs_" + refmap[s]] = diff(r, ref, ctl)
        fam = {}
        for f in DEC + CTL:
            ids = [k for k, x in t.items() if x["fam"] == f]
            if ids: fam[f] = {"new_pct": float(np.mean([r[k] for k in ids]) * 100), "ref_pct": float(np.mean([ref[k] for k in ids if k in ref]) * 100) if any(k in ref for k in ids) else None}
        o["by_family"] = fam
    out[s] = o
    print(s, json.dumps({k: v for k, v in o.items() if k != "verdict_mix"}, indent=1))
    print("  verdict mix:", json.dumps(mix))
if a.out: Path(a.out).write_text(json.dumps(out, indent=1))
