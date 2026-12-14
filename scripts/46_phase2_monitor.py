#!/usr/bin/env python3
"""Blind monitor of a Phase 2 sweep (decision plan, S3a and O4).

Prints, per system directory, the number of run files, how many ended in a verdict, and the O4 class of every
run without a verdict, taken from the error fields alone. It never prints a verdict value, a rationale, a tier,
a claim or a check outcome, and it does not open the verdict object of any run.

Classes of a run without a verdict (O4):
  i    operational: a transport or server fault after the runner's retries (request failed after N attempts: connection
       refused or reset, HTTP 5xx, server absent). Set aside and executed again at most twice (--set-aside).
  ii   content rejection: any HTTP 4xx from the server, including a prompt or output beyond the context length. Data, no verdict.
  iii  system-internal: status budget_exhausted. Data, no verdict.
  u    unclassified (any other status or note, or a status that disagrees with the presence of a verdict object): never set
       aside; the analysis script refuses while any exists.
Also reported, whatever the status: runs with a code block that ended on the memory limit or without a Python traceback
(A1.9 resource failures, class iv), traceback lines in the sweep logs (class v candidates), and code-root lines that differ
from the run root.

    python 46_phase2_monitor.py --out /srv/arbiter_root/arbiter_p2out/gpt-oss-120b --model gpt-oss-120b \
        --root /srv/arbiter_root/arbiter_p2run [--set-aside]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MEM = re.compile(r"MemoryError|Unable to allocate|Cannot allocate memory|std::bad_alloc")
TRACE = re.compile(r"Traceback \(most recent call last\)")
HTTP = re.compile(r"llm error: HTTP (\d{3})")
MAX_REEXEC = 2
SYSTEMS = ("B1", "B3", "B5", "B5c")


TRANSPORT = re.compile(r"request failed after|Connection (?:refused|reset)|URLError|timed out|RemoteDisconnected|HTTP 5\d\d|Bad Gateway|Service Unavailable", re.I)
CONTEXT = re.compile(r"context length|maximum context|too many tokens|HTTP 4\d\d|HTTP Error 4\d\d", re.I)


def has_verdict(d: dict) -> bool:
    return isinstance(d.get("verdict"), dict) and d["verdict"].get("verdict") is not None


def classify(d: dict) -> str | None:
    """None for a run with a verdict (verdict object present). Otherwise 'i', 'ii', 'iii', or 'u' (unclassified: never set
    aside). Reads status and error notes only; a verdict value is never returned or printed."""
    st = d.get("status")
    if has_verdict(d):
        return None if st == "verdict" else "u"               # status and verdict disagree: unclassified, never set aside
    if st == "verdict":
        return "u"
    if st == "budget_exhausted":
        return "iii"
    if st == "llm_error":
        notes = " ".join((t.get("note") or "") for t in d.get("turns", []) if t.get("action") == "invalid")
        if CONTEXT.search(notes):
            return "ii"
        if TRANSPORT.search(notes):
            return "i"
    return "u"


def resource(d: dict) -> bool:
    for t in d.get("turns", []):
        if t.get("action") == "code" and not t.get("exec_ok"):
            err = t.get("stderr") or ""
            if MEM.search(err) or not TRACE.search(err):
                return True
    return False


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the model's output folder (holds runs/ and the sweep logs)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True, help="the run root that every 'code root:' line must equal")
    ap.add_argument("--set-aside", action="store_true", help="move class i runs to attempts/ so that the next invocation of the wrapper executes them again")
    a = ap.parse_args()
    out = Path(a.out)
    att_root = out / "attempts"
    log = att_root / "attempts.jsonl"
    total_i = 0
    moved = 0
    for sysn in SYSTEMS:
        d = out / "runs" / (a.model if sysn == "B1" else f"{a.model}__{sysn}")
        files = sorted(d.glob("*.json")) if d.exists() else []
        n_verdict, cls, res = 0, {}, 0
        for f in files:
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue                                       # being written; read again later
            c = classify(r)
            n_verdict += c is None
            res += resource(r)
            if c is not None:
                cls.setdefault(c, []).append(f)
        reexec = 0
        if a.set_aside and "i" in cls:
            ad = att_root / d.name
            ad.mkdir(parents=True, exist_ok=True)
            for f in cls["i"]:
                k = len(list(ad.glob(f.stem + "_attempt*.json")))
                if k >= MAX_REEXEC:
                    continue                                   # attempts exhausted: stays as data, no verdict
                dest = ad / f"{f.stem}_attempt{k + 1}.json"
                with log.open("a") as fh:
                    fh.write(json.dumps({"run": f"{d.name}/{f.name}", "attempt": k + 1, "class": "i", "sha256": sha(f), "kept_as": str(dest.relative_to(out))}) + "\n")
                f.rename(dest)
                reexec += 1
                moved += 1
        total_i += len(cls.get("i", []))
        logs = sorted(out.glob(f"log_sweep_{sysn}_*.txt"))
        trace = sum(len(TRACE.findall(p.read_text(errors="replace"))) for p in logs)
        bad_root = sum(1 for p in logs for line in p.read_text(errors="replace").splitlines()
                       if "code root:" in line and line.split("code root:")[-1].strip() != a.root)
        print(f"{d.name:28s} files {len(files):4d}  with verdict {n_verdict:4d}  class i {len(cls.get('i', [])):3d}  ii {len(cls.get('ii', [])):3d}  "
              f"iii {len(cls.get('iii', [])):3d}  unclassified {len(cls.get('u', [])):3d}  resource {res:3d}  log tracebacks {trace:3d}  wrong code root {bad_root:3d}"
              + (f"  set aside {reexec}" if a.set_aside else ""))
    print("MONITOR DONE" + ("; run the wrapper again to execute the set-aside runs" if moved else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
