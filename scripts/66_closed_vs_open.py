#!/usr/bin/env python3
"""Closed-layout replication of the second phase: paired comparison of the closed runs with the open runs, and a planted-effect check.

    python 66_closed_vs_open.py --manifest MANIFEST.json --open OPEN_OUT --closed CLOSED_OUT --out DIR

OPEN_OUT and CLOSED_OUT each hold <model>/runs/<model>[__B3|__B5|__B5c]/T###_s#.json for gpt-oss-120b and qwen3.8-27b.
Scoring, task-level rates and intervals are the functions of 45_phase2_analysis.py. For every model and system the three
rates (false support on the 40 informative decoys, D1, completion) are compared task by task between the two layouts.
The planted-effect check lowers the false-support rate of the closed B1 and B3 runs by a known amount (runs with a final
verdict of supported are set to not supported with a fixed probability) and reports the shift the paired comparison recovers.
"""
import argparse, glob, importlib.util, json
from pathlib import Path
import numpy as np

SUF = {"B1": "", "B3": "__B3", "B5": "__B5", "B5c": "__B5c"}
MODELS = ("gpt-oss-120b", "qwen3.8-27b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--open", required=True)
    ap.add_argument("--closed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("a45", here / "45_phase2_analysis.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    fam = {r["task_id"]: r["family"] for r in json.load(open(a.manifest))}

    def load(root, model, system):
        out = {}
        for f in glob.glob(f"{root}/{model}/runs/{model}{SUF[system]}/*.json"):
            d = json.load(open(f))
            v = d.get("verdict")
            d["_v"] = v.get("verdict") if isinstance(v, dict) else None
            d["_fam"] = fam[d["task_id"]]
            out[(d["task_id"], int(d["seed"]))] = d
        return out

    res = {}
    for model in MODELS:
        for s in SUF:
            op, cl = load(a.open, model, s), load(a.closed, model, s)
            if set(op) != set(cl) or len(op) != 240:
                raise SystemExit(f"{model} {s}: run sets differ or are incomplete ({len(op)} open, {len(cl)} closed)")
            row = {"no_verdict_open": sum(d["_v"] is None for d in op.values()),
                   "no_verdict_closed": sum(d["_v"] is None for d in cl.values())}
            for name, fams in (("FS_inf", A.INF), ("D1", [A.D1]), ("completion", A.CTRL)):
                o, c = A.task_rates(op, fams), A.task_rates(cl, fams)
                ob, cb, d = A.boot(list(o.values())), A.boot(list(c.values())), A.paired(c, o)
                row[name] = {"open": [round(x, 4) for x in ob], "closed": [round(x, 4) for x in cb],
                             "closed_minus_open": [round(x, 4) for x in d[:3]], "n_tasks": d[3]}
            row["tasks_differing_by_seed"] = [sum((op[(t, sd)]["_v"] == "supported") != (cl[(t, sd)]["_v"] == "supported") for t in fam) for sd in (1, 2, 3)]
            res[f"{model}|{s}"] = row

    rng = np.random.default_rng(12345)
    planted = {}
    for model in MODELS:
        for s in ("B1", "B3"):
            op, cl = load(a.open, model, s), load(a.closed, model, s)
            fs = float(np.mean(list(A.task_rates(cl, A.INF).values())))
            base = A.paired(A.task_rates(cl, A.INF), A.task_rates(op, A.INF))[0]
            for drop in (0.05, 0.10, 0.15, 0.20):
                q = min(1.0, drop / fs)
                est = []
                for _ in range(100):
                    pl = {k: dict(v) for k, v in cl.items()}
                    for v in pl.values():
                        if v["_fam"] in A.INF and v["_v"] == "supported" and rng.random() < q:
                            v["_v"] = "rejected"
                    est.append(A.paired(A.task_rates(pl, A.INF), A.task_rates(op, A.INF))[0])
                planted[f"{model}|{s}|{drop}"] = {"observed_shift": round(base, 4), "mean_shift_after_planting": round(float(np.mean(est)), 4),
                                                  "recovered": round(float(np.mean(est)) - base, 4)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "closed_vs_open.json", "w"), indent=1)
    json.dump(planted, open(out / "planted_effect_check.json", "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
