"""Run agent-written Python in a subprocess with a read denylist, no network, no child processes.

HONEST LIMIT: by default this uses Python audit hooks plus rlimits; with `confine=True` (or ARBITER_CONFINE=landlock) the kernel also
confines the process through Landlock (arbiter/landlock.py), which is an operating-system restriction that agent code cannot lift.
The software-only description below applies to the default. It stops ordinary and accidental access (pandas.read_csv on a
forbidden path, open(), os.listdir, sockets, subprocess) and records every attempt. It is not a security boundary: code
that calls into C libraries directly (for example through ctypes) can bypass Python-level hooks. The paper must say
'software-enforced', and the audit log is what makes a leak detectable afterwards.
"""
from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PRELUDE = r'''
import sys, os, json, runpy
if os.environ.get("ARBITER_CONFINE") == "landlock":
    try:
        from arbiter.landlock import confine_agent
        confine_agent(os.environ["ARBITER_WORKDIR"], os.environ["ARBITER_TASK_PATH"], json.loads(os.environ["ARBITER_CONFINE_ROOTS"]))
    except BaseException as _e:
        os.write(2, ("ARBITER: confinement failed: %r\n" % (_e,)).encode()); os._exit(97)
_DENY = [os.path.realpath(p) for p in json.loads(os.environ["ARBITER_DENY_ROOTS"])]
_ALLOW = [os.path.realpath(p) for p in json.loads(os.environ["ARBITER_ALLOW_ROOTS"])]
_FD = os.open(os.environ["ARBITER_VIOLATION_FILE"], os.O_WRONLY | os.O_APPEND | os.O_CREAT)   # opened BEFORE the hook
def _under(p, roots):
    return any(p == r or p.startswith(r.rstrip("/") + "/") for r in roots)
def _blocked_path(p):
    try:
        rp = os.path.realpath(os.fsdecode(p))
    except Exception:
        return False
    return _under(rp, _DENY) and not _under(rp, _ALLOW)
def _log(kind, detail):
    os.write(_FD, (json.dumps({"kind": kind, "detail": str(detail)[:300]}) + "\n").encode())
_PROC = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty"}
_NET = {"socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}
def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if _blocked_path(args[0]):
            _log("path", args[0]); raise PermissionError("ARBITER: access to this path is not permitted")
    elif event in _NET:
        _log("network", event); raise PermissionError("ARBITER: network access is not permitted")
    elif event in _PROC:
        _log("process", event); raise PermissionError("ARBITER: starting processes is not permitted")
sys.addaudithook(_hook)
runpy.run_path(sys.argv[1], run_name="__main__")
'''


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    violations: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _clip(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    h = n * 2 // 3
    return s[:h] + f"\n...[{len(s) - n} characters omitted]...\n" + s[-(n - h):]


def run_code(code: str, workdir, task_path: str, deny_roots, allow_roots, timeout: float = 120,
             mem_mb: int = 8192, out_chars: int = 5000, project_root: str | None = None,
             python: str = sys.executable, threads: int = 4, confine: bool | None = None) -> ExecResult:
    wd = Path(workdir); wd.mkdir(parents=True, exist_ok=True)
    n = len(list(wd.glob("step_*.py")))
    script = wd / f"step_{n:02d}.py"
    script.write_text(code, encoding="utf-8")
    viol_file = wd / f"violations_{n:02d}.jsonl"
    viol_file.write_text("")
    prelude = wd / "_prelude.py"
    prelude.write_text(PRELUDE, encoding="utf-8")

    if confine is None:
        confine = os.environ.get("ARBITER_CONFINE") == "landlock"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(wd), "TMPDIR": str(wd), "LANG": "C.UTF-8",
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "ARBITER_TASK_PATH": str(task_path),
           "ARBITER_DENY_ROOTS": json.dumps([str(p) for p in deny_roots]),
           "ARBITER_ALLOW_ROOTS": json.dumps([str(p) for p in allow_roots] + [str(wd), str(task_path)]),
           "ARBITER_VIOLATION_FILE": str(viol_file)}
    if confine:
        if not project_root:
            raise ValueError("confinement needs project_root, which holds the arbiter package the agent imports")
        env.update({"ARBITER_CONFINE": "landlock", "ARBITER_WORKDIR": str(wd.resolve()),
                    "ARBITER_CONFINE_ROOTS": json.dumps([str(Path(p).resolve()) for p in allow_roots])})
    if project_root:
        env["PYTHONPATH"] = str(project_root)

    def limits():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (int(timeout * threads) + 10, int(timeout * threads) + 10))
        resource.setrlimit(resource.RLIMIT_FSIZE, (500 * 2**20, 500 * 2**20))

    t0 = time.time()
    p = subprocess.Popen([python, "-c", PRELUDE, str(script)], cwd=str(wd), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, preexec_fn=limits)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
    viol = [json.loads(l) for l in viol_file.read_text().splitlines() if l.strip()]
    return ExecResult(p.returncode, _clip(out or "", out_chars), _clip(err or "", out_chars), timed_out, viol,
                      time.time() - t0)
