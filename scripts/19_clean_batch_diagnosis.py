#!/usr/bin/env python
"""Why do B5/B5a/B5c complete only 75% of clean_batch? Runs the frozen check library on the held-out batch tasks and prints, per task,
the unadjusted donor-level test and the covariate-adjusted tests (one per categorical covariate). Exploratory, post hoc.
Usage: python scripts/19_clean_batch_diagnosis.py --bench BENCH [--out file.txt]. Use the pinned libraries so BENCH matches the recorded hash."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import checks as C
from arbiter.claims import parse_hypothesis
from arbiter.simulate import PairedMultiome

ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True); ap.add_argument("--out"); a = ap.parse_args()
lines = []
for r in json.load(open(f"{a.bench}/manifest.json")):
    if r["family"] not in ("clean_batch", "batch_confounded_condition"):
        continue
    o = PairedMultiome.load(f"{a.bench}/{r['task_id']}.npz"); sp = parse_hypothesis(r["hypothesis"])
    d = C.donor_level_test(o, sp); st = C.stratified(o, sp)
    adj = "; ".join(f"{s['covariate']}: eff={s['effect']:.3f} p={s['p']:.4f}" for s in st["strata"])
    lines.append(f"{r['task_id']:<34} raw eff={d['effect']:.3f} p={d['p']:.4f} ({d['design']}, {d['n_donors']} donors/arm) | {adj} | stratified_pass={st['pass']}")
print("\n".join(lines))
if a.out: Path(a.out).write_text("\n".join(lines) + "\n")
