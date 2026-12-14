#!/usr/bin/env python
"""make:  .../python scripts/14_rating.py make --bench B --runs-root R --sheet sheet.csv --key key.json
   score: .../python scripts/14_rating.py score --sheet sheet_filled.csv --key key.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import rating
ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
m = sub.add_parser("make"); m.add_argument("--bench", required=True); m.add_argument("--runs-root", required=True)
m.add_argument("--sheet", required=True); m.add_argument("--key", required=True)
s = sub.add_parser("score"); s.add_argument("--sheet", required=True); s.add_argument("--key", required=True)
a = ap.parse_args()
if a.cmd == "make":
    items = rating.pool(a.bench, a.runs_root); ids = rating.make(items, a.sheet, a.key)
    print(f"{len(items)} eligible rejected decoy runs; {len(ids)} sampled with seed {rating.SEED}. Sheet: {a.sheet}  Key (keep apart): {a.key}")
else:
    print(json.dumps(rating.score(a.sheet, a.key), indent=1))
