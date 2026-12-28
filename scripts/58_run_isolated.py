#!/usr/bin/env python3
"""Run a system with the benchmark folder closed to agent code. Same options as 05_run_b1.py.

The runner used for the reported sweeps exempts the benchmark folder, which holds manifest.json with the family and expected
verdict of every task, from the deny list. This wrapper moves that folder to the deny list, so agent code can open only the
file of its own task; the manifest is read by the scoring process alone. No other behaviour changes. The restriction is still
enforced by the interpreter audit hook and not by the operating system. No reported run used this wrapper.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import run_b1, systems                     # noqa: E402


def closed(fn, i_task, i_deny, i_allow):
    def inner(*args, **kw):
        args = list(args)
        bench = str(Path(args[i_task]).resolve().parent)
        args[i_deny] = [*args[i_deny], bench]
        args[i_allow] = [p for p in args[i_allow] if str(Path(p).resolve()) != bench]
        return fn(*args, **kw)
    return inner


def install():
    run_b1.run_task = closed(run_b1.run_task, 2, 6, 7)
    systems.run_system = closed(systems.run_system, 3, 7, 8)


if __name__ == "__main__":
    install()
    raise SystemExit(run_b1.main(sys.argv[1:]))
