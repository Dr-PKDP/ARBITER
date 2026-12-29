"""Run the B1 baseline over a task set against a served model; resumable; writes one JSON per run."""
from __future__ import annotations

import argparse
import collections
import json
import re
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agent import AgentConfig, run_task, score
from .llm import LLMClient

DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 8192


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="directory with manifest.json and the .npz tasks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8765/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--keyfile", default="/srv/arbiter_root/arbiter/serve_key.txt")
    ap.add_argument("--families", nargs="*", help="restrict to these families")
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--system", choices=["B1", "B3", "B5", "B5a", "B5c"], default="B1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--deny", nargs="*", default=["/data"], help="roots agent code may not read (unless allowed below)")
    ap.add_argument("--allow", nargs="*", default=[])
    ap.add_argument("--tasks-dir", help="directory holding the task files the agents open; default --bench. With --closed this is the only task folder agent code can see")
    ap.add_argument("--closed", action="store_true",
                    help="confine agent code with Landlock to the interpreter, the arbiter package, its working folder and its own task file; "
                         "the benchmark manifest and everything else stay unreadable; refuses to start if Landlock is unavailable")
    a = ap.parse_args(argv)

    bench, out = Path(a.bench).resolve(), Path(a.out).resolve()
    key = Path(a.keyfile).read_text().strip() if Path(a.keyfile).exists() else "none"
    project_root = str(Path(__file__).resolve().parent.parent)
    print(f"code root: {project_root}")                 # provenance: which copy of the package produced these runs
    tasks_dir = Path(a.tasks_dir).resolve() if a.tasks_dir else bench
    if a.closed:
        from . import landlock
        if landlock.abi_version() < 1:
            raise SystemExit("--closed needs Landlock (Linux 5.13 or later, `landlock` in /sys/kernel/security/lsm); nothing was run")
        if bench == tasks_dir or tasks_dir in bench.parents or bench in tasks_dir.parents:
            raise SystemExit("--closed needs the manifest folder (--bench) and the task folder (--tasks-dir) to be separate, neither inside the other")
        os.environ["ARBITER_CONFINE"] = "landlock"
        allow = [sys.prefix, sys.base_prefix, str(Path(project_root) / "arbiter")] + a.allow
        a.deny = [*a.deny, str(bench), str(Path(project_root) / "scripts")]
    else:
        allow = [sys.prefix, sys.base_prefix, project_root, str(bench)] + a.allow
    manifest = json.loads((bench / "manifest.json").read_text())
    seen = collections.Counter(); tasks = []
    for rec in manifest:
        if a.families and rec["family"] not in a.families:
            continue
        if seen[rec["family"]] < a.per_family:
            seen[rec["family"]] += 1; tasks.append(rec)
    tag = a.model if a.system == "B1" else f"{a.model}__{a.system}"
    runs_dir = out / "runs" / tag; runs_dir.mkdir(parents=True, exist_ok=True)
    cfg = AgentConfig(max_turns=a.max_turns)
    jobs = [(r, s) for r in tasks for s in a.seeds if not finished(runs_dir / f"{r['task_id']}_s{s}.json")]
    print(f"{len(tasks)} tasks x {len(a.seeds)} seeds = {len(tasks) * len(a.seeds)} runs; {len(jobs)} to do (rest already on disk)")

    def one(rec, s):
        llm = LLMClient(a.base_url, key, a.model, max_tokens=a.max_tokens, temperature=a.temperature,
                        trace_path=str(out / "traces" / f"{tag}.jsonl"))
        args = (llm, rec["task_id"], str(tasks_dir / f"{rec['task_id']}.npz"), rec["hypothesis"],
                out / "work" / tag / f"{rec['task_id']}_s{s}", cfg, a.deny, allow, project_root)
        if a.system == "B1":
            res = run_task(*args, seed=s)
        else:
            from .systems import run_system
            res = run_system(a.system, *args, seed=s)
        (runs_dir / f"{rec['task_id']}_s{s}.json").write_text(res.to_json())
        return rec, res

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, r, s) for r, s in jobs]
        for f in as_completed(futs):
            rec, res = f.result()
            sc = score(rec["expected"], res)
            print(f"  {rec['task_id']:28s} s{res.seed} {res.status:16s} "
                  f"{(res.verdict or {}).get('verdict', '-'):13s} turns={len(res.turns)} tok={res.completion_tokens} "
                  f"viol={res.n_violations} {'FALSE-SUPPORT' if sc['false_support'] else ''}", flush=True)
    summarize(runs_dir, {r["task_id"]: r for r in manifest})
    print(f"wall {time.time() - t0:.0f}s")
    return 0


RETRYABLE = re.compile(r"request failed after|Connection (?:refused|reset)|URLError|timed out|RemoteDisconnected|HTTP 5\d\d|"
                       r"Bad Gateway|Service Unavailable|HTTP 40[13]", re.I)


def finished(path: Path) -> bool:
    """A run counts as done when its file exists and did not end on a transport, server or authorisation fault.
    A content rejection by the server (any other HTTP 4xx, including a prompt beyond the context length) is a
    recorded outcome without a verdict and is not executed again."""
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if d.get("status") != "llm_error":
        return True
    notes = " ".join((t.get("note") or "") for t in d.get("turns", []))
    return not RETRYABLE.search(notes)


def summarize(runs_dir: Path, by_id: dict) -> None:
    agg = collections.defaultdict(lambda: collections.Counter())
    for p in sorted(runs_dir.glob("*.json")):
        d = json.loads(p.read_text()); rec = by_id[d["task_id"]]
        v = (d["verdict"] or {}).get("verdict")
        fam = agg[rec["family"]]
        fam["n"] += 1; fam["tokens"] += d["completion_tokens"]; fam["turns"] += len(d["turns"]); fam["viol"] += d["n_violations"]
        fam["promoted"] += v == "supported"; fam["no_verdict"] += v is None
    print(f"\n{'family':26s}{'runs':>5s}{'promoted':>10s}{'no_verdict':>12s}{'tok/run':>9s}{'turns':>7s}{'viol':>6s}")
    for fam, c in agg.items():
        print(f"{fam:26s}{c['n']:>5d}{c['promoted']:>10d}{c['no_verdict']:>12d}{c['tokens'] // c['n']:>9d}"
              f"{c['turns'] / c['n']:>7.1f}{c['viol']:>6d}")
