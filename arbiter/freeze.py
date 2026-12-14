"""Hash everything a result depends on, so 'frozen' is checkable.

Verification is per file and per entry. A changed or removed entry breaks the freeze; a new file or entry is reported as
ADDED and does not, which lets a held-out module be added later without invalidating results already produced.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

from . import agent, checks, compare, decoys, llm, run_b1, systems

DICT_SECTIONS = ("prompts", "parameters", "code_files", "script_files", "generation_configs", "lock_files")
SCALAR_SECTIONS = ("benchmark_manifest", "serving_config")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def collect(bench_dir, root=None, models_dir="/srv/arbiter_root/arbiter/models") -> dict:
    root = Path(root or Path(__file__).resolve().parent.parent)
    code = {f.name: sha(f.read_bytes()) for f in sorted((root / "arbiter").glob("*.py"))}
    scripts = {f.name: sha(f.read_bytes()) for f in sorted((root / "scripts").glob("*")) if f.is_file()}
    gens, locks = {}, {}
    md = Path(models_dir)
    if md.exists():
        gens = {d.name: sha((d / "generation_config.json").read_bytes()) for d in sorted(md.iterdir())
                if d.is_dir() and (d / "generation_config.json").exists()}
        locks = {f.name: sha(f.read_bytes()) for f in sorted(md.glob("*.lock.json"))}
    return {
        "prompts": {n: sha(t.encode()) for n, t in {"system_B1": agent.SYSTEM_PROMPT, "coord_plan_B3": systems.COORD_PLAN_B3,
                                                     "coord_plan_B5": systems.COORD_PLAN_B5, "coord_synth": systems.COORD_SYNTH}.items()},
        "parameters": {"alpha": checks.ALPHA, "min_donors": checks.MIN_DONORS, "noninferiority_margin": compare.NONINF_MARGIN,
                       "max_turns_per_agent": agent.AgentConfig().max_turns, "exec_timeout": agent.AgentConfig().exec_timeout,
                       "temperature": run_b1.DEFAULT_TEMPERATURE, "max_tokens": run_b1.DEFAULT_MAX_TOKENS,
                       "top_p": inspect.signature(llm.LLMClient.__init__).parameters["top_p"].default,
                       "generator_version": decoys.GENERATOR_VERSION, "p_lure": decoys.P_LURE},
        "benchmark_manifest": sha((Path(bench_dir) / "manifest.json").read_bytes()),
        "serving_config": sha((root / "configs" / "serving.json").read_bytes()),
        "code_files": code,
        "script_files": scripts,
        "generation_configs": gens,
        "lock_files": locks,
    }


def diff(recorded: dict, current: dict) -> dict:
    """Return {'changed': [...], 'removed': [...], 'added': [...]}. Only 'changed' and 'removed' break a freeze."""
    out = {"changed": [], "removed": [], "added": []}
    rec = dict(recorded)
    if "model_weights_lock_sha256" in rec and "lock_files" not in rec:             # manifests written before lock files were listed
        rec["lock_files"] = {"models.lock.json": rec["model_weights_lock_sha256"]}
    for sec in SCALAR_SECTIONS:
        if sec in rec and sec in current and rec[sec] != current[sec]:
            out["changed"].append(sec)
    for sec in DICT_SECTIONS:
        if sec not in rec:
            continue
        a, b = rec[sec], current.get(sec, {})
        for k in sorted(a):
            if k not in b:
                out["removed"].append(f"{sec}.{k}")
            elif a[k] != b[k]:
                out["changed"].append(f"{sec}.{k}")
        for k in sorted(set(b) - set(a)):
            out["added"].append(f"{sec}.{k}")
    return out


def compare_manifests(a: dict, b: dict) -> dict:
    """Same as diff but symmetric in intent: what differs between two recorded manifests."""
    return diff(a, b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench")
    ap.add_argument("--out")
    ap.add_argument("--verify")
    ap.add_argument("--compare", nargs=2, metavar=("OLD.json", "NEW.json"))
    ap.add_argument("--models-dir", default="/srv/arbiter_root/arbiter/models")
    a = ap.parse_args(argv)
    if a.compare:
        d = compare_manifests(json.loads(Path(a.compare[0]).read_text()), json.loads(Path(a.compare[1]).read_text()))
        for k in ("changed", "removed", "added"):
            print(f"{k.upper()} ({len(d[k])}):", *d[k], sep="\n  " if d[k] else " ")
        return 0
    if not a.bench:
        ap.error("--bench is required")
    cur = collect(a.bench, models_dir=a.models_dir)
    if a.verify:
        d = diff(json.loads(Path(a.verify).read_text()), cur)
        if d["added"]:
            print("ADDED (allowed, not in the recorded manifest):\n  " + "\n  ".join(d["added"]))
        broken = d["changed"] + d["removed"]
        print("FREEZE INTACT: nothing recorded has changed" if not broken else
              "FREEZE BROKEN:\n  " + "\n  ".join([f"CHANGED {x}" for x in d["changed"]] + [f"REMOVED {x}" for x in d["removed"]]))
        return 0 if not broken else 1
    if a.out:
        Path(a.out).write_text(json.dumps(cur, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in cur.items() if k not in ("code_files", "script_files")}, indent=1, sort_keys=True))
    return 0
