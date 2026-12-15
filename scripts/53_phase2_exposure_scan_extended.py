#!/usr/bin/env python3
"""Extended scan of stored Phase 2 runs for code that could reach the presented manifest without naming it.

Reads every run record under --runs (turn text and executor output) and reports, per pattern group, system and model,
the runs that contain a match, with the run file names. The groups add to those of 42_phase2_exposure_scan.py: fragments
of the manifest name, json strings, parent-directory traversal, file-opening and file-reading calls, directory
listings, dynamic import or evaluation calls and process creation. It changes no record and no analysis.

    python 53_phase2_exposure_scan_extended.py --runs /srv/arbiter_root/arbiter_p2out --out phase2_exposure_scan_extended.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

PATTERNS = {
    "fragment of the manifest name": r"mani(?!pulat)",
    "json string": r"\.json",
    "parent-directory traversal": r"\.\./",
    "file opening or reading": r"\bopen\(|read_text|read_bytes|read_csv|json\.load|pickle\.load|np\.fromfile|h5py|ZipFile|tarfile",
    "directory listing or tree walk": r"os\.walk|scandir|listdir|\.glob\(|glob\.glob|\.rglob\(|\.iterdir\(",
    "dynamic import or evaluation": r"__import__|\bexec\(|(?<![\w.])eval\(|base64\.b64decode",
    "process creation": r"subprocess|os\.system|popen",
    "benchmark folder named": r"bench_p2|bench/",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    hits = {k: defaultdict(list) for k in PATTERNS}
    n_runs = 0
    for f in sorted(p for p in Path(a.runs).rglob("*.json") if "runs" in p.parts):
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(rec, dict) or "turns" not in rec:
            continue
        n_runs += 1
        text = "\n".join(str(t.get("content", "")) + "\n" + str(t.get("stdout", "")) + "\n" + str(t.get("stderr", ""))
                         for t in rec["turns"] if isinstance(t, dict))
        for k, pat in PATTERNS.items():
            if re.search(pat, text):
                hits[k][f.parent.name].append(f.name)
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
