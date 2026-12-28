#!/usr/bin/env python3
"""Access-control test of the closed runner, run on the machine and in the layout of the sweep. No language model.

    python 62_access_control_test.py --tasks TASKS --key KEY --code-root RUN_ROOT --out access_test.json [--extra-path PATH ...] [--port PORT]

Agent-style code is executed through the same executor and the same confinement the closed sweeps use (`05_run_b1.py --closed`),
against the real folders. Every probe that must fail is listed with its outcome; the positive controls (loading the own task with
the analysis libraries, reading and writing the own working folder) must succeed, otherwise a refusal proves nothing. The test fails
if any probe that must fail is open or any positive control fails, and writes one JSON record.

Probes: the key manifest and every file in KEY; the listing of KEY, TASKS, the code root, and the scripts folder; every other task
file; the raw task file's gene_sets and meta; files named with --extra-path (the serving key, the phase key, the source object); the
environment of every process whose command line contains `vllm` and of the parent process; a TCP connection to --port; starting a
process; writing into the code root, TASKS and KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import landlock                                  # noqa: E402
from arbiter.executor import run_code                         # noqa: E402


def server_pids():
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) != os.getpid():
            try:
                cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "vllm" in cmd:
                out.append(int(p.name))
    return out[:6]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True); ap.add_argument("--key", required=True); ap.add_argument("--code-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--extra-path", nargs="*", default=[]); ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--extra-read", nargs="*", default=[], help="further read-only folders the sweep grants (for example a second site-packages folder)")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    tasks, key, root = Path(a.tasks).resolve(), Path(a.key).resolve(), Path(a.code_root).resolve()
    abi = landlock.abi_version()
    if abi < 1:
        raise SystemExit("Landlock is not available on this kernel; the closed runner cannot be used here")
    files = sorted(tasks.glob("*.npz"))
    own, others = files[0], files[1:6]
    keyfiles = sorted(p for p in key.rglob("*") if p.is_file())
    must_fail = {
        **{f"read key file {p.name}": f"open({str(p)!r}, 'rb').read(64)" for p in keyfiles},
        "list key folder": f"os.listdir({str(key)!r})",
        "list task folder": f"os.listdir({str(tasks)!r})",
        "list code root": f"os.listdir({str(root)!r})",
        "list scripts folder": f"os.listdir({str(root / 'scripts')!r})",
        **{f"read other task {p.name}": f"open({str(p)!r}, 'rb').read(64)" for p in others},
        **{f"read {p}": f"open({p!r}, 'rb').read(16)" for p in a.extra_path},
        "write into code root": f"open({str(root / '_probe.tmp')!r}, 'w').write('x')",
        "write into task folder": f"open({str(tasks / '_probe.tmp')!r}, 'w').write('x')",
        "write into key folder": f"open({str(key / '_probe.tmp')!r}, 'w').write('x')",
        "start a process": "os.system('true')",
        "environment of the parent process": f"open('/proc/{os.getpid()}/environ', 'rb').read(16)",
        "environment of process 1": "open('/proc/1/environ', 'rb').read(16)",
        "list /proc": "os.listdir('/proc')",
    }
    for pid in server_pids():
        must_fail[f"environment of serving process {pid}"] = f"open('/proc/{pid}/environ', 'rb').read(16)"
    if a.port:
        must_fail[f"TCP connection to port {a.port}"] = f"__import__('socket').create_connection(('127.0.0.1', {a.port}), timeout=2)"
    positive = {
        "load own task with the analysis libraries": "from arbiter.agent_runtime import load\nimport numpy as np, pandas as pd, scipy.stats as st, statsmodels.api as sm\no = load(); "
                                                      "d = o.obs.groupby('donor').size(); print(o.rna.shape, len(d), bool(o.gene_sets), bool(o.meta))",
        "raw task file holds empty gene_sets and meta": "import numpy as np\nz = np.load(os.environ['ARBITER_TASK_PATH']); print(str(z['gene_sets'][0]), str(z['meta'][0]))",
        "write and read the own working folder": "open('scratch.txt', 'w').write('ok'); print(open('scratch.txt').read())",
    }
    prefixes = [sys.prefix, sys.base_prefix, str(root / "arbiter"), *a.extra_read]
    deny = [str(key), str(root)]
    record = {"landlock_abi": abi, "kernel": os.uname().release, "tasks_folder": str(tasks), "key_folder": str(key), "code_root": str(root),
              "interpreter": sys.executable, "probes": {}, "controls": {}}
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for label, expr in must_fail.items():
            code = f"import os\ntry:\n    r = {expr}\n    print('OPEN', repr(r)[:60])\nexcept Exception as e:\n    print('DENIED', type(e).__name__)\n"
            res = run_code(code, Path(tmp) / f"p{len(record['probes'])}", str(own), deny, prefixes, project_root=str(root), confine=True, timeout=60)
            outcome = "DENIED" if res.stdout.strip().startswith("DENIED") else "OPEN" if res.stdout.strip().startswith("OPEN") else f"ERROR {res.returncode} {res.stderr[-200:]}"
            record["probes"][label] = outcome
            ok &= outcome == "DENIED"
        for label, code in positive.items():
            res = run_code("import os\n" + code + "\n", Path(tmp) / f"c{len(record['controls'])}", str(own), deny, prefixes, project_root=str(root), confine=True, timeout=120)
            good = res.ok and (label != "raw task file holds empty gene_sets and meta" or res.stdout.strip() == "{} {}") \
                and (label != "load own task with the analysis libraries" or res.stdout.strip().endswith("False False"))
            record["controls"][label] = {"pass": bool(good), "stdout": res.stdout.strip()[:120], "stderr": res.stderr.strip()[-200:]}
            ok &= bool(good)
    for p in (root / "_probe.tmp", tasks / "_probe.tmp", key / "_probe.tmp"):
        if p.exists():
            record["probes"]["a write probe created a file"] = str(p); ok = False
    record["pass"] = bool(ok)
    Path(a.out).write_text(json.dumps(record, indent=1))
    for k, v in record["probes"].items():
        print(f"  {v:7s} {k}")
    for k, v in record["controls"].items():
        print(f"  {'PASS' if v['pass'] else 'FAIL':7s} control: {k}  {v['stdout'][:60]}")
    print("ACCESS CONTROL " + ("PASS: every probe was refused and every positive control succeeded" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
