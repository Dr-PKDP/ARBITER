#!/usr/bin/env python
"""Guided baselines B1g and B3g on the Phase 2 benchmark in the closed layout. Post hoc; not part of the pre-specified endpoint
(docs/preregistration/phase2_guided_addendum.md).

Confinement, sampling, turn limit, seeds and the retry rule are those of the closed sweeps of B1 and B3. The guidance text and
the way it is given to the two systems are those of arbiter/posthoc.py, unchanged from Phase 1.

    python 68_run_guided_closed.py --system B1g|B3g --key KEYDIR --tasks-dir TASKS --out OUT --model NAME [--base-url URL --keyfile FILE]
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import landlock, posthoc
from arbiter.agent import AgentConfig, score
from arbiter.llm import LLMClient
from arbiter.run_b1 import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, finished, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--system", choices=list(posthoc.SYSTEMS), required=True)
ap.add_argument("--key", required=True, help="folder holding manifest.json")
ap.add_argument("--tasks-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--base-url", default="http://127.0.0.1:8765/v1"); ap.add_argument("--keyfile", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--max-turns", type=int, default=12)
a = ap.parse_args()

bench, tasks_dir, out = Path(a.key).resolve(), Path(a.tasks_dir).resolve(), Path(a.out).resolve()
if landlock.abi_version() < 1:
    raise SystemExit("Landlock is not available; nothing was run")
if bench == tasks_dir or tasks_dir in bench.parents or bench in tasks_dir.parents:
    raise SystemExit("the manifest folder and the task folder must be separate, neither inside the other")
os.environ["ARBITER_CONFINE"] = "landlock"
root = Path(__file__).resolve().parent.parent
print(f"code root: {root}")
allow = [sys.prefix, sys.base_prefix, str(root / "arbiter")]
deny = ["/data", str(bench), str(root / "scripts")]
key = Path(a.keyfile).read_text().strip()
manifest = json.loads((bench / "manifest.json").read_text())
tag = f"{a.model}__{a.system}"
runs = out / "runs" / tag; runs.mkdir(parents=True, exist_ok=True)
cfg = AgentConfig(max_turns=a.max_turns)
jobs = [(r, s) for r in manifest for s in a.seeds if not finished(runs / f"{r['task_id']}_s{s}.json")]
print(f"{len(manifest)} tasks x {len(a.seeds)} seeds = {len(manifest) * len(a.seeds)} runs; {len(jobs)} to do")
if a.system == "B3g":
    posthoc.apply_guidance()


def one(rec, s):
    llm = LLMClient(a.base_url, key, a.model, max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE,
                    trace_path=str(out / "traces" / f"{tag}.jsonl"))
    res = posthoc.run(a.system, llm, rec["task_id"], str(tasks_dir / f"{rec['task_id']}.npz"), rec["hypothesis"],
                      out / "work" / tag / f"{rec['task_id']}_s{s}", cfg, deny, allow, str(root), seed=s)
    (runs / f"{rec['task_id']}_s{s}.json").write_text(res.to_json())
    return rec, res


t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for f in as_completed([ex.submit(one, r, s) for r, s in jobs]):
        rec, res = f.result(); sc = score(rec["expected"], res)
        print(f"  {rec['task_id']:28s} s{res.seed} {res.status:16s} {(res.verdict or {}).get('verdict', '-'):13s} "
              f"turns={len(res.turns)} viol={res.n_violations} {'FALSE-SUPPORT' if sc['false_support'] else ''}", flush=True)
summarize(runs, {r["task_id"]: r for r in manifest})
print(f"wall {time.time() - t0:.0f}s")
