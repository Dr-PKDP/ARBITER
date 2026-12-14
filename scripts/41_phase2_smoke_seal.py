#!/usr/bin/env python3
"""Seal the eight smoke runs of A1.8 and print their operational fields only.

Reads every run file under SMOKE_DIR/runs/, prints for each run its system, model,
termination status, the type of any harness exception noted in its turns, and the number
of code blocks that failed with a memory error or failed with no Python traceback (taken
as a resource or time limit), with token counts and wall time. Never prints a verdict, a
claim, a rationale or any turn content. Writes a seal of every file under SMOKE_DIR and
exits 1 if any stop condition of A1.8 holds.

    python 41_phase2_smoke_seal.py --smoke /srv/arbiter_root/arbiter_p2out/smoke_gpt-oss-120b \
        --out phase2_smoke_seal_gpt-oss-120b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

MEM = re.compile(r"MemoryError|Unable to allocate|Cannot allocate memory|std::bad_alloc")
TRACE = re.compile(r"Traceback \(most recent call last\)")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    smoke, outp = Path(a.smoke), Path(a.out)
    if outp.exists():
        raise SystemExit(f"{outp} exists; refusing to overwrite")
    rows, stop = [], []
    for f in sorted((smoke / "runs").glob("*/*.json")):
        d = json.loads(f.read_text())
        code = [t for t in d["turns"] if t.get("action") == "code"]
        mem = sum(1 for t in code if not t.get("exec_ok") and MEM.search(t.get("stderr") or ""))
        limit = sum(1 for t in code if not t.get("exec_ok") and not TRACE.search(t.get("stderr") or "")
                    and not MEM.search(t.get("stderr") or ""))
        harness = sorted({n for t in d["turns"] for n in re.findall(r"llm error: (\w+)", t.get("note") or "")})
        row = {"run": f.parent.name + "/" + f.name, "status": d["status"], "code_blocks": len(code),
               "memory_failures": mem, "no_traceback_failures": limit, "harness_notes": harness,
               "completion_tokens": d["completion_tokens"], "wall_seconds": round(d["wall_seconds"], 1)}
        rows.append(row)
        print(json.dumps(row))
        if mem:
            stop.append(f"{row['run']}: memory failure in agent code")
        if d["status"] == "llm_error":
            stop.append(f"{row['run']}: run ended on a client error")
    files = {str(p.relative_to(smoke)): sha(p) for p in sorted(smoke.rglob("*")) if p.is_file()}
    outp.write_text(json.dumps({"runs": rows, "files": files, "stop": stop}, indent=1, sort_keys=True))
    print(f"sealed {len(files)} files in {outp} (sha256 {sha(outp)})")
    print("SMOKE PASSED" if not stop and len(rows) == 4 else f"SMOKE STOP: {stop or ['expected 4 runs per model, found ' + str(len(rows))]}")
    return 1 if stop or len(rows) != 4 else 0


if __name__ == "__main__":
    raise SystemExit(main())
