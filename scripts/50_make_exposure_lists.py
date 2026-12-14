#!/usr/bin/env python3
"""Convert the record of script 42 for one model into the task lists that script 45 reads for V3(d) (decision plan O5).

    python 50_make_exposure_lists.py --scan phase2_exposure_scan_MODEL.json --model MODEL --out exposure_MODEL.json

Only the B3 and B5 runs of the model are used (groups MODEL__B3 and MODEL__B5). Tier 1: tasks with a B3 or B5 run that names
manifest.json, the key, build_final or task_manifest, names the server working folder or the run root, or writes into the benchmark
folder. Tier 2: tasks whose only exposure is a directory listing or tree walk. The output holds task identifiers only.
"""
import argparse
import json
import re
from pathlib import Path

TIER1 = ["manifest.json", "key file", "build_final", "task_manifest", "server working folder", "run root", "writes into the benchmark folder"]
TIER2 = ["directory listing or tree walk"]

ap = argparse.ArgumentParser()
ap.add_argument("--scan", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if Path(a.out).exists():
    raise SystemExit(f"{a.out} exists; refusing to overwrite")
scan = json.loads(Path(a.scan).read_text())
groups = {f"{a.model}__B3", f"{a.model}__B5"}
unknown = [p for p in scan["files"] if p not in TIER1 + TIER2]
if unknown:
    raise SystemExit(f"patterns not assigned to a tier: {unknown}")


def tasks(patterns):
    found = set()
    for p in patterns:
        for g, names in scan["files"].get(p, {}).items():
            if g in groups:
                for n in names:
                    m = re.match(r"(T\d{3})_s[123]\.json$", n)
                    if not m:
                        raise SystemExit(f"unexpected run file name {n}")
                    found.add(m.group(1))
    return found


t1 = tasks(TIER1)
t2 = tasks(TIER2) - t1
Path(a.out).write_text(json.dumps({"tier1": sorted(t1), "tier2": sorted(t2)}, indent=1))
print(f"{a.model}: tier 1 {len(t1)} tasks; tier 2 only {len(t2)} tasks")
