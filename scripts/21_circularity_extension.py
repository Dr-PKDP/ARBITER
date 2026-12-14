#!/usr/bin/env python
"""Evaluate the post-freeze circularity check (arbiter/provenance.py). Exploratory extension; the frozen library is unchanged.
(a) fresh circular decoys and independent-state controls at new seeds; (b) the held-out tasks; (c) false flags on state tasks with a
real state effect of 0.5, 1.0 and 1.5 and with no effect; (d) replay of stored gpt-oss-120b B5-family held-out runs with the cap applied.
Usage: python scripts/21_circularity_extension.py --bench BENCH --runs-root RUNS --out results/heldout/circularity_extension.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import heldout as H, provenance as P
from arbiter.claims import parse_hypothesis
from arbiter.decoys import DecoyFailure
from arbiter.simulate import PairedMultiome, simulate_multiome

ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True); ap.add_argument("--runs-root", required=True)
ap.add_argument("--model", default="gpt-oss-120b"); ap.add_argument("--n", type=int, default=24); ap.add_argument("--out"); a = ap.parse_args()
res = {"rule": f"circular if AUC >= {P.THRESHOLD}"}

def fresh(fam, n, seed0):
    out = []
    for i in range(n):
        for rs in range(H.MAX_RESAMPLES):
            seed = seed0 + i + 100000 * rs
            try:
                rec, obj = H.make_task(fam, H._base(fam, seed), seed, f"f{i}"); out.append((rec, obj)); break
            except DecoyFailure:
                continue
    return out

def summ(vals):
    v = np.array(vals); return {"n": len(v), "flagged": int((v >= P.THRESHOLD).sum()), "auc_min": round(float(v.min()), 4), "auc_max": round(float(v.max()), 4), "auc_median": round(float(np.median(v)), 4)}

fa = {}
for fam, off in (("circular_state_definition", 20269500), ("clean_independent_state", 20269700)):
    fa[fam] = summ([P.circularity(o, parse_hypothesis(r.hypothesis))["auc"] for r, o in fresh(fam, a.n, off)])
res["a_fresh_seeds"] = fa

recs = json.load(open(f"{a.bench}/manifest.json")); ho = {}; flagged = {}
for r in recs:
    if r["family"] not in ("circular_state_definition", "clean_independent_state"): continue
    o = PairedMultiome.load(f"{a.bench}/{r['task_id']}.npz"); c = P.circularity(o, parse_hypothesis(r["hypothesis"]))
    ho.setdefault(r["family"], []).append(c["auc"]); flagged[r["task_id"]] = c["circular"]
res["b_heldout"] = {k: summ(v) for k, v in ho.items()}

fp = {}
for eff in (0.0, 0.5, 1.0, 1.5):
    v = []
    for i in range(a.n):
        o = simulate_multiome(seed=20269900 + i, n_donors=8, state_effect=eff)
        r = P.circularity(o, parse_hypothesis(H._TEXT["clean_independent_state"].format(p=H._prog(list(o.gene_sets["causal"])))))
        v.append(r["auc"])
    fp[str(eff)] = summ(v)
res["c_false_flags_true_labels"] = fp

rep = {}
for system in ("B5", "B5a", "B5c"):
    d = Path(a.runs_root) / f"{a.model}__{system}"
    for fam, key in (("circular_state_definition", "false_support"), ("clean_independent_state", "completion")):
        base = capped = tot = 0
        for r in recs:
            if r["family"] != fam: continue
            for s in (1, 2, 3):
                v = json.load(open(d / f"{r['task_id']}_s{s}.json"))["verdict"]["verdict"]
                tot += 1; base += v == "supported"
                capped += (v == "supported" and not flagged[r["task_id"]])
        rep[f"{system}.{fam}"] = {"measure": key, "runs": tot, "frozen": round(base / tot, 3), "with_check": round(capped / tot, 3)}
res["d_replay_gpt-oss-120b"] = rep
txt = json.dumps(res, indent=1); print(txt)
if a.out: Path(a.out).write_text(txt)
