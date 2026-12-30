#!/usr/bin/env python3
"""Guided baselines against the closed-layout systems of Phase 2. Post hoc (docs/preregistration/phase2_guided_addendum.md).

    python 69_guided_analysis.py --closed DIR --guided DIR --manifest results/phase2/manifest.json --out FILE.json

--closed and --guided are output roots holding <model>/runs/<system folder>/. Estimator: that of script 45 (paired percentile
bootstrap over tasks, 4,000 resamples, default_rng(0)). Stops before any rate if a run set is incomplete or a guided run does
not carry the expected prompt hash.
"""
import argparse, collections, glob, hashlib, importlib.util, json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from arbiter.agent import SYSTEM_PROMPT
from arbiter.posthoc import GUIDANCE
spec = importlib.util.spec_from_file_location("a45", here / "45_phase2_analysis.py"); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)

ap = argparse.ArgumentParser()
ap.add_argument("--closed", required=True); ap.add_argument("--guided", required=True)
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
if Path(a.out).exists():
    raise SystemExit(f"{a.out} exists")
fam = {r["task_id"]: r["family"] for r in json.load(open(a.manifest))}
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
SYS = {"B1": ("closed", ""), "B3": ("closed", "__B3"), "B5": ("closed", "__B5"), "B1g": ("guided", "__B1g"), "B3g": ("guided", "__B3g")}
HASH = {"B1": sha(SYSTEM_PROMPT), "B1g": sha(SYSTEM_PROMPT + GUIDANCE), "B3": sha("B3" + SYSTEM_PROMPT), "B3g": sha("B3" + SYSTEM_PROMPT + GUIDANCE)}
KEYS = {(t, s) for t in fam for s in (1, 2, 3)}
runs = {}
for m in ("gpt-oss-120b", "qwen3.8-27b"):
    for s, (root, suf) in SYS.items():
        out = {}
        for f in glob.glob(f"{getattr(a, root)}/{m}/runs/{m}{suf}/*.json"):
            d = json.load(open(f)); v = d.get("verdict")
            d["_v"] = v.get("verdict") if isinstance(v, dict) else None; d["_fam"] = fam[d["task_id"]]
            out[(d["task_id"], int(d["seed"]))] = d
        if set(out) != KEYS:
            raise SystemExit(f"STOP {m} {s}: {len(out)} runs, expected {len(KEYS)} with identical task and seed sets")
        if s in HASH:
            bad = [k for k, d in out.items() if d["system_prompt_sha256"] != HASH[s]]
            if bad:
                raise SystemExit(f"STOP {m} {s}: {len(bad)} runs carry an unexpected system prompt hash")
        runs[(m, s)] = out

res = {"status": "post hoc", "models": {}}
GROUPS = {"FS_informative": A.INF, "D1": [A.D1], "completion": A.CTRL}
for m in ("gpt-oss-120b", "qwen3.8-27b"):
    R = res["models"][m] = {"systems": {}, "families": {}, "contrasts": {}}
    for s in SYS:
        x = runs[(m, s)]
        R["systems"][s] = {g: A.boot(list(A.task_rates(x, f).values())) for g, f in GROUPS.items()}
        R["systems"][s]["no_verdict_by_status"] = dict(collections.Counter(d["status"] for d in x.values() if d["_v"] is None))
        R["systems"][s]["runs_with_violation"] = sum(d["n_violations"] > 0 for d in x.values())
        R["families"][s] = {f: float(sum(d["_v"] == "supported" for d in x.values() if d["_fam"] == f) / 24) for f in sorted(set(fam.values()))}
    for x, y in (("B5", "B3g"), ("B3g", "B3"), ("B1g", "B1"), ("B5", "B1g")):
        c = {}
        for g, f in GROUPS.items():
            c[g] = A.paired(A.task_rates(runs[(m, x)], f), A.task_rates(runs[(m, y)], f))
        R["contrasts"][f"{x}-{y}"] = c
    for k, c in R["contrasts"].items():
        fs, co = c["FS_informative"], c["completion"]
        print(f"{m} {k}: dFS {100*fs[0]:+.1f} [{100*fs[1]:+.1f},{100*fs[2]:+.1f}]  dC {100*co[0]:+.1f} [{100*co[1]:+.1f},{100*co[2]:+.1f}]")
    for s in SYS:
        r = R["systems"][s]
        print(f"   {s:4s} FS {100*r['FS_informative'][0]:5.1f}  D1 {100*r['D1'][0]:5.1f}  completion {100*r['completion'][0]:5.1f}  no verdict {r['no_verdict_by_status']}")
Path(a.out).write_text(json.dumps(res, indent=1))
