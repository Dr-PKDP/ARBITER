#!/usr/bin/env python3
"""Report how many stored Phase 2 runs name a path or call that reaches the key, the source files or the manifest.

Reads every run record under --runs (turn text and executor output) and counts, per pattern, system and
model, the runs that contain it. Reports counts and run file names only; it changes no record and no
analysis, as A1.12 provides.

    python 42_phase2_exposure_scan.py --runs /srv/arbiter_root/arbiter_p2out --out phase2_exposure_scan.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

PATTERNS = {
    "manifest.json": r"manifest\.json",
    "key file": r"phase2_key",
    "build_final": r"build_final",
    "task_manifest": r"task_manifest",
    "server working folder": r"arbiter_confirmatory",
    "run root": r"arbiter_p2run",
    "directory listing or tree walk": r"os\.walk|scandir|listdir|\.glob\(|\.rglob\(|\.iterdir\(",
    "writes into the benchmark folder": r"(open\([^)]*['\"]w|\.write_text|\.to_csv|np\.save|\.savez)[^\n]*bench",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    files = sorted(p for p in Path(a.runs).rglob("*.json") if "runs" in p.parts)
    hits = {k: defaultdict(list) for k in PATTERNS}
    n_runs = 0
    for f in files:
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(rec, dict) or "turns" not in rec:
            continue
        n_runs += 1
        text = "\n".join(str(t.get("content", "")) + "\n" + str(t.get("stdout", "")) + "\n" + str(t.get("stderr", ""))
                         for t in rec["turns"] if isinstance(t, dict))
        grp = f"{f.parent.name}"
        for k, pat in PATTERNS.items():
            if re.search(pat, text):
                hits[k][grp].append(f.name)
    out = {"runs_scanned": n_runs, "patterns": PATTERNS,
           "counts": {k: {g: len(v) for g, v in d.items()} for k, d in hits.items()},
           "files": {k: dict(d) for k, d in hits.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"{n_runs} runs scanned; record {a.out} (sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()})")
    for k, d in out["counts"].items():
        print(f"  {k:36s} {sum(d.values())} runs" + (f"  {d}" if d else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
