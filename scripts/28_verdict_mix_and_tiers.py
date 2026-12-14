#!/usr/bin/env python
"""Verdict mix per family and system, and the tier / count-based tier of the B5 runs, from stored confirmatory run directories.
Usage: python scripts/28_verdict_mix_and_tiers.py RUNS_DIR/runs/<model> BASE_NAME OUT.json   (e.g. .../confirm_qwen/runs qwen3.8-27b)"""
import collections, glob, json, re, sys
root, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
res = {"mix": {}, "tiers": {}}
for s, dn in (("B1", ""), ("B3", "__B3"), ("B5", "__B5"), ("B5a", "__B5a"), ("B5c", "__B5c")):
    mix = collections.defaultdict(collections.Counter)
    for f in glob.glob(f"{root}/{base}{dn}/*.json"):
        r = json.load(open(f)); fam = re.match(r"(.+)_\d+$", r["task_id"]).group(1)
        mix[fam][(r.get("verdict") or {}).get("verdict") or "none"] += 1
        e = r.get("extras") or {}
        if s == "B5" and "naive_tier" in e:
            res["tiers"].setdefault(fam, collections.Counter())[f"units={e['independent_units']} tier={e['tier']} naive={e['naive_tier']} required={e['required_tier']}"] += 1
    res["mix"][s] = {k: dict(v) for k, v in mix.items()}
res["tiers"] = {k: dict(v) for k, v in res["tiers"].items()}
json.dump(res, open(out, "w"), indent=1); print("written", out)
