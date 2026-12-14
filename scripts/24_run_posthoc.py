#!/usr/bin/env python
"""Run B1, B3, B5, B1g or B3g on a benchmark; resumable; one JSON per run. Same options and output layout as 05_run_b1.py.
B1g and B3g add statistical guidance (arbiter/posthoc.py). Run in the bio environment."""
import argparse, collections, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.agent import AgentConfig, run_task, score
from arbiter.llm import LLMClient
from arbiter import posthoc
from arbiter.run_b1 import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base-url", default="http://127.0.0.1:8765/v1"); ap.add_argument("--model", required=True)
ap.add_argument("--keyfile", default="/srv/arbiter_root/arbiter/serve_key.txt")
ap.add_argument("--families", nargs="*"); ap.add_argument("--per-family", type=int, default=20)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--system", choices=["B1", "B3", "B5", "B1g", "B3g"], required=True)
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-turns", type=int, default=12)
ap.add_argument("--deny", nargs="*", default=["/data"]); ap.add_argument("--allow", nargs="*", default=[])
a = ap.parse_args()
bench, out = Path(a.bench).resolve(), Path(a.out).resolve()
key = Path(a.keyfile).read_text().strip() if Path(a.keyfile).exists() else "none"
root = str(Path(__file__).resolve().parent.parent); print("code root:", root)
allow = [sys.prefix, sys.base_prefix, root, str(bench)] + a.allow
manifest = json.loads((bench / "manifest.json").read_text())
seen = collections.Counter(); tasks = []
for rec in manifest:
    if a.families and rec["family"] not in a.families: continue
    if seen[rec["family"]] < a.per_family: seen[rec["family"]] += 1; tasks.append(rec)
tag = a.model if a.system == "B1" else f"{a.model}__{a.system}"
runs = out / "runs" / tag; runs.mkdir(parents=True, exist_ok=True)
cfg = AgentConfig(max_turns=a.max_turns)
jobs = [(r, s) for r in tasks for s in a.seeds if not (runs / f"{r['task_id']}_s{s}.json").exists()]
print(f"{len(tasks)} tasks x {len(a.seeds)} seeds; {len(jobs)} to do")
if a.system == "B3g": posthoc.apply_guidance()
def one(rec, s):
    llm = LLMClient(a.base_url, key, a.model, max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE,
                    trace_path=str(out / "traces" / f"{tag}.jsonl"))
    args = (llm, rec["task_id"], str(bench / f"{rec['task_id']}.npz"), rec["hypothesis"], out / "work" / tag / f"{rec['task_id']}_s{s}",
            cfg, a.deny, allow, root)
    if a.system == "B1": res = run_task(*args, seed=s)
    elif a.system in posthoc.SYSTEMS: res = posthoc.run(a.system, *args, seed=s)
    else:
        from arbiter.systems import run_system
        res = run_system(a.system, *args, seed=s)
    (runs / f"{rec['task_id']}_s{s}.json").write_text(res.to_json()); return rec, res
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for f in as_completed([ex.submit(one, r, s) for r, s in jobs]):
        rec, res = f.result(); sc = score(rec["expected"], res)
        print(f"  {rec['task_id']:28s} s{res.seed} {res.status:16s} {(res.verdict or {}).get('verdict','-'):13s} "
              f"turns={len(res.turns)} tok={res.completion_tokens} {'FALSE-SUPPORT' if sc['false_support'] else ''}", flush=True)
summarize(runs, {r["task_id"]: r for r in manifest}); print(f"wall {time.time()-t0:.0f}s")
