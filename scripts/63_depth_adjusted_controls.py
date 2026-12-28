#!/usr/bin/env python3
"""Sequencing depth in the released tasks: association with the compared groups and effect of two depth adjustments. No language model.

    python 63_depth_adjusted_controls.py --tasks TASKS --key KEY --out depth_adjusted.json [--families FAMILY ...]

Depth of a cell is its total RNA count over all genes of the task file. For every task with an expression claim the script reports
  association  Spearman correlation of depth with the compared groups, over all cells and as the mean over donors;
  raw          the donor-level test of the program score that the frozen framework uses (mean log1p count of the program genes);
  normalised   the same test with counts scaled to the median depth of the task before the program score is formed, and the
               framework's verdict on the scaled object;
  adjusted     the same test on program scores from which the within-donor linear effect of log depth, estimated jointly with
               donor and group, was removed.
For each family it counts the tasks that keep a positive effect with p <= 0.05 and the same direction in every donor under each
version. TASKS holds the task files and KEY the manifest with families and expected verdicts (the folders of the closed runner).
Exploratory; writes one new file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import checks as C, oracle as O                                   # noqa: E402
from arbiter.agent_runtime import load                                         # noqa: E402
from arbiter.claims import parse_hypothesis                                    # noqa: E402


def depth_of(o):
    return np.asarray(o.rna.sum(1), dtype=float).ravel()


def adjusted_scores(score, depth, donor, group, hi):
    """Remove the linear effect of log depth estimated within donors, jointly with the group."""
    x = np.log(np.maximum(depth, 1.0))
    df = pd.DataFrame({"s": score, "x": x, "d": donor, "g": (group == hi).astype(float)})
    xc = df.x - df.groupby("d").x.transform("mean"); gc = df.g - df.groupby("d").g.transform("mean"); sc = df.s - df.groupby("d").s.transform("mean")
    X = np.column_stack([xc, gc]); beta = np.linalg.lstsq(X, sc.to_numpy(), rcond=None)[0]
    return score - beta[0] * (x - x.mean()), float(beta[0])


def one(rec, o, spec):
    obs = o.obs; hi = spec.hi
    d = depth_of(o); g = obs[spec.group_col].to_numpy(); keep = np.isin(g, [spec.hi, spec.lo])
    ind = (g == hi).astype(float)
    rho_all = float(stats.spearmanr(d[keep], ind[keep])[0])
    per = []
    for _, idx in obs[keep].groupby("donor").groups.items():
        pos = obs.index.get_indexer(idx)
        if ind[pos].std() > 0:
            per.append(stats.spearmanr(d[pos], ind[pos])[0])
    out = {"task_id": rec["task_id"], "family": rec["family"], "expected": rec["expected"], "cells": int(keep.sum()),
           "donors": int(obs.donor[keep].nunique()), "spearman_depth_group": rho_all,
           "spearman_depth_group_within_donor_mean": float(np.nanmean(per)) if per else None,
           "median_depth": {k: float(np.median(d[keep & (g == v)])) for k, v in (("hi", hi), ("lo", spec.lo))}}
    s0 = C._scores(o, spec, "rna")
    versions = {"raw": s0}
    scale = (np.median(d[keep]) / np.maximum(d, 1.0))[:, None]
    n = type("O", (), {})(); n.__dict__.update(o.__dict__); n.rna = o.rna * scale
    versions["normalised"] = C._scores(n, spec, "rna")
    versions["adjusted"], out["beta_log_depth"] = adjusted_scores(s0, d, obs.donor.to_numpy(), g, hi)
    for name, s in versions.items():
        t = C.donor_level_test(o, spec, "rna", scores=s)
        out[name] = {"effect": t["effect"], "p": t["p"], "n_donors": t["n_donors"], "every_donor_positive": bool(t["consistent"]),
                     "kept": bool(t["effect"] > 0 and t["p"] <= 0.05 and t["consistent"])}
    r = O.evaluate(n, spec)
    out["framework_on_normalised"] = {"verdict": r.verdict, "tier": r.tier}
    out["framework_on_raw"] = {"verdict": (r0 := O.evaluate(o, spec)).verdict, "tier": r0.tier}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="*")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    rows = json.loads((Path(a.key) / "manifest.json").read_text())
    res = []
    for rec in rows:
        if a.families and rec["family"] not in a.families:
            continue
        o = load(str(Path(a.tasks) / f"{rec['task_id']}.npz"))
        spec = parse_hypothesis(rec["hypothesis"])
        try:
            res.append(one(rec, o, spec))
        except Exception as e:           # a task whose claim is not an expression claim is listed, not skipped silently
            res.append({"task_id": rec["task_id"], "family": rec["family"], "error": f"{type(e).__name__}: {e}"})
        print(res[-1].get("task_id"), res[-1].get("family"), res[-1].get("error", ""), flush=True)
    fam = {}
    for r in res:
        if "error" in r:
            fam.setdefault(r["family"], {"errors": 0})["errors"] = fam.get(r["family"], {}).get("errors", 0) + 1; continue
        f = fam.setdefault(r["family"], {"errors": 0, "tasks": 0, "rho": [], "rho_within": [], "kept": {"raw": 0, "normalised": 0, "adjusted": 0}, "verdict": {}})
        f["tasks"] += 1; f["rho"].append(r["spearman_depth_group"])
        if r["spearman_depth_group_within_donor_mean"] is not None:
            f["rho_within"].append(r["spearman_depth_group_within_donor_mean"])
        for k in f["kept"]:
            f["kept"][k] += r[k]["kept"]
        v = r["framework_on_normalised"]["verdict"]; f["verdict"][v] = f["verdict"].get(v, 0) + 1
    for f in fam.values():
        for k in ("rho", "rho_within"):
            if k in f:
                v = f.pop(k); f[k + "_median"] = float(np.median(v)) if v else None
    Path(a.out).write_text(json.dumps({"families": fam, "tasks": res}, indent=1, default=str))
    print(json.dumps(fam, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
