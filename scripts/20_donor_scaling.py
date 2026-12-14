#!/usr/bin/env python
"""Pass rate of the framework's covariate-adjusted donor-level rule on clean-batch controls as donors per arm increase.
Builds verified clean_batch tasks with the held-out generator at several donor counts and applies checks.donor_level_test and
checks.stratified (no language model involved). Exploratory, run after the held-out report; seeds are outside all earlier ranges.
Usage: python scripts/20_donor_scaling.py --donors 8 12 16 24 --tasks 24 --out results/heldout/donor_scaling.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import checks as C, heldout as H
from arbiter.claims import parse_hypothesis
from arbiter.decoys import DecoyFailure

ap = argparse.ArgumentParser(); ap.add_argument("--donors", type=int, nargs="+", default=[8, 12, 16, 24])
ap.add_argument("--tasks", type=int, default=24); ap.add_argument("--seed0", type=int, default=20269000); ap.add_argument("--out"); a = ap.parse_args()
out = {}
for n in a.donors:
    H.N_DONORS = n
    raw = strat = made = 0
    for i in range(a.tasks):
        for resample in range(H.MAX_RESAMPLES):
            seed = a.seed0 + 1000 * n + i + 100000 * resample
            try:
                rec, obj = H.make_task("clean_batch", H._base("clean_batch", seed), seed, f"x{n}_{i}")
                break
            except DecoyFailure:
                continue
        else:
            continue
        sp = parse_hypothesis(rec.hypothesis); made += 1
        d = C.donor_level_test(obj, sp)
        raw += (d["p"] <= C.ALPHA and d["effect"] > 0); strat += bool(C.stratified(obj, sp)["pass"])
    out[n] = {"donors_per_arm": n // 2, "tasks": made, "unadjusted_p_le_0.05": raw, "stratified_rule_pass": strat,
              "pass_rate": round(strat / made, 3) if made else None}
    print(n, out[n], flush=True)
if a.out: Path(a.out).write_text(json.dumps(out, indent=1))
