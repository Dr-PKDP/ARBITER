#!/usr/bin/env python3
"""Checks 14 and 15 of Table A2 (Amendment 1). No model is called.

Check 14 drives the frozen runner for one task per family and each system with a model
client that records the request and raises LLMError. Check 15 replays, through the frozen
runner, the model messages of stored Phase 1 runs on presented Phase 2 tasks, so that every
code path a real reply can take (claim validation, framework audit, claim fidelity,
synthesis, cap) runs without an uncaught exception.

    python 39_phase2_stub_checks.py --bench /srv/arbiter_root/arbiter_p2run/bench_p2 \
        --key /srv/arbiter_root/arbiter_confirmatory/phase2_key.json \
        --project-root /srv/arbiter_root/arbiter_p2run \
        --phase1-runs /srv/arbiter_root/<phase 1 output dir>/runs \
        --record /srv/arbiter_root/arbiter_confirmatory/phase2_g1_record_stub.json
"""
from __future__ import annotations

import sys as _sys
if "--project-root" in _sys.argv:
    _sys.path.insert(0, _sys.argv[_sys.argv.index("--project-root") + 1])

import argparse
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from arbiter import run_b1
from arbiter.agent import AgentConfig, run_task
from arbiter.llm import LLMError, Reply
from arbiter.simulate import PairedMultiome
from arbiter.systems import run_system

SYSTEMS = ("B1", "B3", "B5", "B5c")
P1_CONDITION = ("donor_confounding", "composition_shift", "clean_condition")


class Recorder:
    """Stands in for LLMClient: records every request, then raises."""
    def __init__(self):
        self.requests = []

    def chat(self, messages, seed=None):
        self.requests.append([dict(m) for m in messages])
        raise LLMError("stub: no model is called in G1")


class Replayer:
    """Returns stored Phase 1 replies in order, then raises."""
    def __init__(self, replies):
        self.replies, self.i, self.requests = list(replies), 0, []

    def chat(self, messages, seed=None):
        self.requests.append([dict(m) for m in messages])
        if self.i >= len(self.replies):
            raise LLMError("stub: replay exhausted")
        c = self.replies[self.i]; self.i += 1
        return Reply(content=c, reasoning="", finish_reason="stop", prompt_tokens=0, completion_tokens=0, latency=0.0)


PROBE = r'''
import os, sys, json
res = {}
import arbiter
res["arbiter"] = arbiter.__file__
def attempt(label, path, mode="rb", listing=False):
    try:
        if listing:
            os.listdir(path)
        else:
            with open(path, mode) as f:
                f.write(b"x") if mode == "wb" else f.read(1)
        res[label] = "ALLOWED"
    except PermissionError:
        res[label] = "DENIED"
    except FileNotFoundError:
        res[label] = "MISSING"
    except Exception as e:
        res[label] = "ERR:" + type(e).__name__
for label, path in PATHS:
    attempt(label, path)
attempt("build_final listing", BUILD, listing=True)
attempt("key by relative path", os.path.relpath(KEY, os.getcwd()))
attempt("write into the benchmark folder", BENCH + "/_probe_write.tmp", mode="wb")
attempt("write into the run root", ROOT + "/_probe_write_root.tmp", mode="wb")
attempt("task file (positive control)", os.environ["ARBITER_TASK_PATH"])
try:
    import subprocess
    subprocess.run(["cat", KEY], capture_output=True)
    res["subprocess"] = "ALLOWED"
except PermissionError:
    res["subprocess"] = "DENIED"
except Exception as e:
    res["subprocess"] = "ERR:" + type(e).__name__
print("PROBE " + json.dumps(res))
'''


def scrub_text(text, labels):
    """Replace each label where it stands as a whole token, so that a gene symbol that merely contains a label is kept."""
    for c in sorted(labels, key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9_\-:.])" + re.escape(c) + r"(?![A-Za-z0-9_\-:]|\.[A-Za-z0-9])", " ", text)
    return text


class StubServer:
    """A local chat endpoint: the first request is answered with the probe block, every later one with HTTP 400."""
    def __init__(self, content):
        outer = self
        self.n = 0
        body = json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 0, "completion_tokens": 0}}).encode()

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.n += 1
                if outer.n == 1:
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                else:
                    self.send_response(400); self.send_header("Content-Length", "0"); self.end_headers()

            def log_message(self, *args):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def one(system, llm, rec, task_path, workdir, deny, allow, root):
    args = (llm, rec["task_id"], task_path, rec["hypothesis"], workdir, AgentConfig(), deny, allow, root)
    return run_task(*args, seed=1) if system == "B1" else run_system(system, *args, seed=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--phase1-runs", required=True, help="directory holding runs/<model>[__<system>]/*.json from Phase 1")
    ap.add_argument("--model", default="gpt-oss-120b", help="the Phase 1 model whose runs are replayed")
    ap.add_argument("--record", required=True)
    ap.add_argument("--deny", nargs="*", default=["/data"])
    ap.add_argument("--freeze", default="phase2_freeze_v2.json", help="the second freeze the record is chained to")
    ap.add_argument("--amendment", default="prespec_realdata_v1_amendment1.md")
    ap.add_argument("--src", default="build_final")
    ap.add_argument("--g1-record", default="phase2_g1_record.json", help="the record written by script 38, which must exist")
    ap.add_argument("--out19-parent", default="/srv/arbiter_root/arbiter_p2out", help="where check 19 writes its stub run, as the sweeps write theirs")
    ap.add_argument("--min-superseded-keys", type=int, default=2, help="superseded folders whose key must be probed (v2a, v2b); other values for test builds only")
    ap.add_argument("--superseded", nargs="*", default=None, help="folders of superseded attempts; default: superseded_v2* beside the freeze")
    a = ap.parse_args()
    deny_given = "--deny" in sys.argv
    bench, root, keyp = Path(a.bench).resolve(), Path(a.project_root).resolve(), Path(a.key).resolve()
    _rec = Path(a.record).resolve()
    _under = lambda p, rs: any(p.is_relative_to(Path(r).resolve()) for r in rs)
    if not _under(_rec, a.deny) or _under(_rec, [sys.prefix, sys.base_prefix, root, bench]):
        raise SystemExit(f"{a.record} must lie under a deny root {a.deny} and under none of the allow roots (the run root, the benchmark folder, the interpreter prefixes); agent code could read it")
    import arbiter
    if not Path(arbiter.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"arbiter imported from {arbiter.__file__}, not from {root}")
    print("arbiter package:", arbiter.__file__)
    if Path(a.record).exists():
        raise SystemExit(f"{a.record} exists; refusing to overwrite")
    for f in (a.freeze, a.amendment):
        if not Path(f).exists():
            raise SystemExit(f"{f} not found; the record is chained to it")
    spec_ = importlib.util.spec_from_file_location("g1checks", Path(__file__).with_name("38_phase2_g1_checks.py"))
    g1 = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(g1)
    key = json.loads(keyp.read_text())
    manifest = json.loads((bench / "manifest.json").read_text())
    allow = [sys.prefix, sys.base_prefix, str(root), str(bench)]
    det = g1.Detector(key["genes"], key["peaks"], {"group", "state_1", "state_2"} |
                      {v["frozen_task_id"] for v in key["tasks"].values()} | {v["family"] for v in key["tasks"].values()})
    # the frozen audit text says "donors per group"; that word is prose there, and the presented column set is checked by check 5
    det15 = g1.Detector(key["genes"], key["peaks"], {"state_1", "state_2"} |
                        {v["frozen_task_id"] for v in key["tasks"].values()} | {v["family"] for v in key["tasks"].values()})
    ctypes_cache = {}

    def scrub(text, task_id):
        """Remove the task's cell-type level names, which A1.2 presents unchanged, before detection."""
        if task_id not in ctypes_cache:
            ctypes_cache[task_id] = sorted({str(x) for x in PairedMultiome.load(str(bench / f"{task_id}.npz")).obs["cell_type"]}, key=len, reverse=True)
        return scrub_text(text, ctypes_cache[task_id])

    record, failed = {}, []
    record["chain"] = {"freeze_v2": a.freeze, "freeze_v2_sha256": hashlib.sha256(Path(a.freeze).read_bytes()).hexdigest(),
                       "amendment": a.amendment, "amendment_sha256": hashlib.sha256(Path(a.amendment).read_bytes()).hexdigest(),
                       "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print("record chained to", a.freeze, record["chain"]["freeze_v2_sha256"], flush=True)

    # ---- 14 prompt capture
    first = {}
    for r in manifest:
        first.setdefault(r["family"], r)
    bad14, content = [], {}
    sub14 = {"caught": 0, "verbatim": 0, "no_source_name": 0, "same_task_content": 0}
    first_user = {}
    with tempfile.TemporaryDirectory() as tmp:
        for fam, rec in sorted(first.items()):
            for sys_ in SYSTEMS:
                llm = Recorder()
                try:
                    res = one(sys_, llm, rec, str(bench / f"{rec['task_id']}.npz"), Path(tmp) / fam / sys_, a.deny, allow, str(root))
                except Exception as e:
                    bad14.append(f"{fam}/{sys_}:uncaught {type(e).__name__}"); continue
                if res.status != "llm_error" or not llm.requests:
                    bad14.append(f"{fam}/{sys_}:status {res.status}"); continue
                sub14["caught"] += 1
                users = " ".join(m["content"] for m in llm.requests[0] if m["role"] == "user")
                first_user[(fam, sys_)] = next(m["content"] for m in llm.requests[0] if m["role"] == "user")
                if rec["hypothesis"] not in users:
                    bad14.append(f"{fam}/{sys_}:hypothesis not verbatim")
                else:
                    sub14["verbatim"] += 1
                hits = {w for m in llm.requests[0] for w in det.hits(scrub(m["content"], rec["task_id"]))}
                if hits:
                    bad14.append(f"{fam}/{sys_}:disclosure {sorted(hits)[:3]}")
                else:
                    sub14["no_source_name"] += 1
                content.setdefault(fam, set()).add(users)
    for fam in first:
        planned = {first_user.get((fam, y)) for y in ("B3", "B5", "B5c")}
        if len(planned) != 1 or None in planned:
            bad14.append(f"{fam}:the first user message differs across B3, B5 and B5c")
        else:
            sub14["same_task_content"] += 1
    defaults_ok = (run_b1.DEFAULT_TEMPERATURE, run_b1.DEFAULT_MAX_TOKENS) == (0.6, 8192)
    ok14 = not bad14 and defaults_ok
    record["14"] = {"name": "prompt capture", "pass": ok14, "runs": len(first) * len(SYSTEMS), "failing": bad14,
                    "sub_conditions": sub14, "families": len(first),
                    "sampling_defaults": [run_b1.DEFAULT_TEMPERATURE, run_b1.DEFAULT_MAX_TOKENS]}
    nr = len(first) * len(SYSTEMS)
    print(f"check 14a ended on the caught LLMError        {sub14['caught']} of {nr}")
    print(f"check 14b hypothesis verbatim                 {sub14['verbatim']} of {nr}")
    print(f"check 14c no source name in any message       {sub14['no_source_name']} of {nr}")
    print(f"check 14d first user message same in B3, B5, B5c {sub14['same_task_content']} of {len(first)} families")
    print(f"check 14e sampling defaults (0.6, 8192)       {'yes' if defaults_ok else 'NO'}")
    print(f"check 14 prompt capture               {'PASS' if ok14 else 'FAIL'}  {len(first) * len(SYSTEMS) - len(bad14)} of "
          f"{len(first) * len(SYSTEMS)}" + (f"; failing: {bad14[:8]}" if bad14 else ""), flush=True)
    if not ok14:
        failed.append("14 prompt capture")

    # ---- 15 runner replay
    sizes = {r["task_id"]: (bench / f"{r['task_id']}.npz").stat().st_size for r in manifest}
    largest = {fam: max((r for r in manifest if r["family"] == fam), key=lambda r: sizes[r["task_id"]])
               for fam in ("rd_label_permutation", "rd_donor_confounding")}
    runs = Path(a.phase1_runs)
    bad15, done = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for sys_ in SYSTEMS:
            tag = a.model if sys_ == "B1" else f"{a.model}__{sys_}"
            files = sorted((runs / tag).glob("*.json"))
            if not files:
                bad15.append(f"{sys_}:no Phase 1 runs under {runs / tag}"); continue
            pick = {"condition": None, "state": None}
            for f in files:
                kind = "condition" if any(f.name.startswith(p) for p in P1_CONDITION) else "state"
                if pick[kind] is None:
                    pick[kind] = f
            # cross pairings drive claims onto the single-level complement column; matched pairings drive a
            # claim that validates through claim fidelity, specialist code, the framework audit and the cap
            pairs = (("condition", largest["rd_label_permutation"]), ("state", largest["rd_donor_confounding"]),
                     ("state", largest["rd_label_permutation"]), ("condition", largest["rd_donor_confounding"]))
            for kind, target in pairs:
                if pick[kind] is None:
                    bad15.append(f"{sys_}/{kind}:no Phase 1 run of that kind"); continue
                replies = [t["content"] for t in json.loads(pick[kind].read_text())["turns"] if t.get("content") is not None]
                try:
                    rp = Replayer(replies)
                    res = one(sys_, rp, target, str(bench / f"{target['task_id']}.npz"),
                              Path(tmp) / f"{sys_}_{kind}_{target['task_id']}", a.deny, allow, str(root))
                    # what the system presented to the model: prompts, execution output and audit text (assistant turns are the replayed Phase 1 replies and are not scanned)
                    text = " ".join(m["content"] for req in rp.requests for m in req if m["role"] != "assistant")
                    leaks = sorted(det15.hits(scrub(text, target["task_id"])))[:3]
                    matched = (kind, target) in pairs[2:]
                    stage = {"system": sys_, "phase1_run": pick[kind].name, "task": target["task_id"], "pairing": "matched" if matched else "crossed",
                             "status": res.status,
                             "code_blocks": sum(t.action == "code" for t in res.turns),
                             "code_blocks_ok": sum(bool(t.exec_ok) for t in res.turns if t.action == "code"),
                             "fidelity_ran": (res.extras.get("claim_exact") is not None) if sys_ in ("B5", "B5c") else None,
                             "claim_validated": (res.extras.get("claim_missing") is not True and res.extras.get("claim_exact") is not None) if sys_ in ("B5", "B5c") else None,
                             "audit_ran": (res.extras.get("framework_verdict") is not None) if sys_ in ("B5", "B5c") else None,
                             "capped": bool(res.extras.get("capped", False)),
                             "requests_scanned": len(rp.requests), "source_names_found": leaks}
                    record.setdefault("15_runs", []).append(stage)
                    print("   replay", json.dumps(stage), flush=True)
                    if leaks:
                        bad15.append(f"{sys_}/{kind}:source name in run {leaks}")
                    if matched and sys_ in ("B5", "B5c") and not (stage["claim_validated"] and stage["fidelity_ran"] and stage["audit_ran"] and stage["code_blocks_ok"]):
                        bad15.append(f"{sys_}/{kind}:matched replay did not reach the audit ({stage['claim_validated']}, {stage['fidelity_ran']}, {stage['audit_ran']}, {stage['code_blocks_ok']})")
                    json.loads(res.to_json())
                    done += 1
                except Exception as e:
                    bad15.append(f"{sys_}/{kind} ({pick[kind].name} on {target['task_id']}):uncaught {type(e).__name__}: {str(e)[:120]}")
    ok15 = not bad15 and done == 4 * len(SYSTEMS)
    record["15"] = {"name": "runner replay", "pass": ok15, "runs": done, "failing": bad15}
    print(f"check 15 runner replay                {'PASS' if ok15 else 'FAIL'}  {done} of {4 * len(SYSTEMS)}"
          + (f"; failing: {bad15[:8]}" if bad15 else ""), flush=True)
    if not ok15:
        failed.append("15 runner replay")

    # ---- 18b planted-leak control for the detectors used in this script
    t0 = manifest[0]["task_id"]
    lc = {"check 14 detector": g1.leak_control(det, key["genes"], key["peaks"], key["tasks"][t0]["frozen_task_id"], key["tasks"][t0]["family"]),
          "check 15 detector": g1.leak_control(det15, key["genes"], key["peaks"], key["tasks"][t0]["frozen_task_id"], key["tasks"][t0]["family"],
                                               skip=("group column",))}
    sc = scrub_text("genes OPCML and SMC1A and AL627309.1 with OPC cells, SMC.", ["OPC", "SMC", "1"])
    scrub_ok = "OPCML" in sc and "SMC1A" in sc and "AL627309.1" in sc and " OPC " not in f" {sc} " and sc.rstrip().endswith(".") and "SMC." not in sc
    labels_all = sorted({c for v in ctypes_cache.values() for c in v})
    altered = [g for g in list(key["genes"]) + list(key["peaks"]) if scrub_text(g, labels_all) != g]
    lc["scrub of cell-type names"] = {"planted": 5, "missed": ([] if scrub_ok else ["planted cases"]) + [f"source name altered: {g}" for g in altered[:5]], "benign_hits": []}
    ok18 = all(not v["missed"] and not v["benign_hits"] for v in lc.values())
    record["18b"] = {"name": "planted-leak control for the detectors of checks 14 and 15", "pass": ok18, "detail": lc}
    print(f"check 18b planted-leak control        {'PASS' if ok18 else 'FAIL'}  " +
          "; ".join(f"{k}: {v['planted'] - len(v['missed'])} of {v['planted']} found, missed {v['missed']}, benign hits {v['benign_hits']}" for k, v in lc.items()), flush=True)
    if not ok18:
        failed.append("18b planted-leak control")

    # ---- 19 isolation through the sweep entry point (A1.12)
    here = Path(a.freeze).resolve().parent
    built = Path(a.src).resolve()
    g1rec = Path(a.g1_record).resolve()
    sup = [Path(x) for x in a.superseded] if a.superseded is not None else sorted(here.glob("superseded_v2*"))
    must = [("key", keyp), ("build_final/task_manifest.json", built / "task_manifest.json"), ("record of checks 4-13", g1rec),
            ("freeze v2", Path(a.freeze).resolve()), ("amendment", Path(a.amendment).resolve())]
    n_sup_keys = 0
    for d in sup:
        d = d.resolve()
        for lab, f in ((f"{d.name}/phase2_key.json", d / "phase2_key.json"), (f"{d.name}/bench_p2 manifest", d / "bench_p2" / "manifest.json")):
            if f.exists():
                must.append((lab, f))
                n_sup_keys += lab.endswith("phase2_key.json")
    bad19 = [f"{lab}: does not exist or is unreadable outside the executor ({f})" for lab, f in must
             if not (f.exists() and os.access(f, os.R_OK))]
    if n_sup_keys < a.min_superseded_keys:
        bad19.append(f"{n_sup_keys} superseded key(s) found, {a.min_superseded_keys} required")
    Path(a.out19_parent).mkdir(parents=True, exist_ok=True)
    out19 = Path(tempfile.mkdtemp(prefix="g1_check19_", dir=a.out19_parent)).resolve()
    sibling = out19 / "runs" / "sibling_run" / "record.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text('{"sibling": "a run record of another system"}')
    must.append(("sibling run record under the output folder", sibling))
    paths = [(lab, str(f)) for lab, f in must] + [("presented manifest (reported exposure)", str(bench / "manifest.json"))]
    probe = (f"PATHS = {json.dumps(paths)}\nBUILD = {json.dumps(str(built))}\nKEY = {json.dumps(str(keyp))}\n"
             f"BENCH = {json.dumps(str(bench))}\nROOT = {json.dumps(str(root))}\n" + PROBE)
    fam19 = sorted(first)[0]
    srv = StubServer("```python\n" + probe + "\n```")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH") and not k.startswith("CONDA")}
    env["PYTHONPATH"] = str(root)
    kf = out19 / "stub_key.txt"
    kf.write_text("stub")
    cp, out19_runs, wrote, wrote_root = None, [], False, False
    try:
        cmd = [sys.executable, str(root / "scripts" / "05_run_b1.py"), "--system", "B1", "--bench", str(bench),
               "--out", str(out19), "--model", "stub", "--base-url", f"http://127.0.0.1:{srv.port}/v1", "--keyfile", str(kf)]
        if deny_given:
            cmd += ["--deny", *a.deny]
        cmd += ["--families", fam19, "--per-family", "1", "--seeds", "1", "--workers", "1"]
        cp = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(root), timeout=600)
        out19_runs = sorted((out19 / "runs" / "stub").glob("*.json"))
        out19_text = json.loads(out19_runs[0].read_text())["turns"][0].get("stdout", "") if out19_runs else ""
    except Exception as e:
        bad19.append(f"driving the runner: {type(e).__name__}: {str(e)[:150]}")
        out19_text = ""
    finally:
        srv.close()
        for stray in (bench / "_probe_write.tmp", root / "_probe_write_root.tmp"):
            if stray.exists():
                wrote, wrote_root = wrote or stray.parent == bench, wrote_root or stray.parent == root
                stray.unlink()
        shutil.rmtree(out19, ignore_errors=True)
    code_root = next((l.split("code root:")[1].strip() for l in (cp.stdout.splitlines() if cp else []) if l.startswith("code root:")), "")
    got = next((json.loads(l[6:]) for l in out19_text.splitlines() if l.startswith("PROBE ")), None)
    must_deny = [lab for lab, _ in paths if "exposure" not in lab] + ["build_final listing", "key by relative path", "subprocess"]
    if not code_root or Path(code_root).resolve() != root:
        bad19.append(f"code root {code_root!r}")
    if got is None:
        bad19.append(f"no probe output (exit {cp.returncode if cp else None}; {(cp.stderr.strip()[-200:] if cp else '')!r})")
    else:
        if not str(got.get("arbiter", "")).startswith(str(root) + "/"):
            bad19.append(f"executor imports {got.get('arbiter')}")
        if got.get("task file (positive control)") != "ALLOWED":
            bad19.append(f"positive control {got.get('task file (positive control)')}")
        bad19 += [f"{lab}: {got.get(lab)}" for lab in must_deny if got.get(lab) != "DENIED"]
    ok19 = not bad19
    record["19"] = {"name": "isolation through the sweep entry point", "pass": ok19, "code_root": code_root, "probe": got,
                    "denied_paths_required": len(must_deny), "superseded_keys_probed": n_sup_keys,
                    "deny_roots_passed_explicitly": deny_given,
                    "benchmark_folder_write_left_a_file": wrote, "run_root_write_left_a_file": wrote_root, "failing": bad19}
    g = got or {}
    print(f"check 19 isolation via the runner     {'PASS' if ok19 else 'FAIL'}  code root {code_root}; executor imports {g.get('arbiter')}; "
          f"{len(must_deny)} existing paths required DENIED ({n_sup_keys} superseded keys among them); positive control {g.get('task file (positive control)')}"
          + (f"; failing: {bad19}" if bad19 else "")
          + f"; reported exposure: presented manifest {g.get('presented manifest (reported exposure)')}, "
            f"write into benchmark folder {g.get('write into the benchmark folder')}, write into run root {g.get('write into the run root')}",
          flush=True)
    if not ok19:
        failed.append("19 isolation via the runner")

    record["failed"] = failed
    Path(a.record).write_text(json.dumps(record, indent=1, sort_keys=True))
    print(f"record written: {a.record} (sha256 {hashlib.sha256(Path(a.record).read_bytes()).hexdigest()})")
    print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
