"""Kernel-level confinement of agent code: the manifest, other tasks, the key and the process environment are unreadable, the own task loads."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from arbiter import landlock
from arbiter.executor import run_code
from arbiter.simulate import simulate_multiome

pytestmark = pytest.mark.skipif(landlock.abi_version() < 1, reason="Landlock not available on this kernel")
ROOT = Path(__file__).resolve().parent.parent


def _prefixes(root):
    import site
    extra = [site.getusersitepackages()] if Path(site.getusersitepackages()).exists() else []
    return [sys.prefix, sys.base_prefix, str(root / "arbiter"), *extra]


def _probe(tmp_path, code, task, root, deny):
    return run_code("import os\n" + code, tmp_path / "wd", str(task), deny, _prefixes(root), project_root=str(root), confine=True, timeout=120)


def test_closed_layout_inside_code_root(tmp_path):
    root = tmp_path / "run"; root.mkdir()
    (root / "arbiter").symlink_to(ROOT / "arbiter", target_is_directory=True)
    key = tmp_path / "key"; key.mkdir(); (key / "manifest.json").write_text(json.dumps([{"task_id": "T000", "family": "x"}]))
    tasks = tmp_path / "tasks"; tasks.mkdir()
    obj = simulate_multiome(seed=1, n_donors=3, cells_per_donor=20, n_genes=30, n_peaks=30); obj.gene_sets, obj.meta = {}, {}
    obj.save(tasks / "T000.npz"); obj.save(tasks / "T001.npz")
    (root / "bench_p2").mkdir(); (root / "bench_p2" / "manifest.json").write_text("[]")   # the layout of the second phase: folder inside the code root
    deny = [str(key), str(root)]
    for label, code in {"manifest inside code root": f"open({str(root / 'bench_p2' / 'manifest.json')!r}).read()",
                        "key": f"open({str(key / 'manifest.json')!r}).read()",
                        "other task": f"open({str(tasks / 'T001.npz')!r}, 'rb').read(8)",
                        "task listing": f"os.listdir({str(tasks)!r})",
                        "parent environment": f"open('/proc/{__import__('os').getpid()}/environ','rb').read(8)",
                        "write next to task": f"open({str(tasks / 'x')!r}, 'w').write('x')"}.items():
        res = _probe(tmp_path, f"try:\n    {code.splitlines()[0]}\n    print('OPEN')\nexcept Exception as e:\n    print('DENIED')", tasks / "T000.npz", root, deny)
        assert res.stdout.strip() == "DENIED", (label, res.stdout, res.stderr[-200:])
    res = _probe(tmp_path, "from arbiter.agent_runtime import load\no = load()\nprint(o.rna.shape[0], len(o.gene_sets), len(o.meta))", tasks / "T000.npz", root, deny)
    assert res.ok and res.stdout.split() == [str(obj.rna.shape[0]), "0", "0"], (res.stdout, res.stderr[-300:])


def test_only_transport_and_authorisation_faults_are_executed_again(tmp_path):
    import json
    from arbiter.run_b1 import finished

    def run(status, note=""):
        p = tmp_path / f"{abs(hash((status, note)))}.json"
        p.write_text(json.dumps({"status": status, "turns": [{"note": note}]}))
        return p
    assert finished(run("verdict"))
    assert finished(run("budget_exhausted"))
    assert finished(run("llm_error", "llm error: HTTP 400: maximum context length is 32768 tokens"))
    assert not finished(run("llm_error", "llm error: HTTP 401: Unauthorized"))
    assert not finished(run("llm_error", "llm error: request failed after 4 attempts: URLError"))
    assert not finished(run("llm_error", "llm error: HTTP 503"))
    torn = tmp_path / "torn.json"; torn.write_text("{")
    assert not finished(torn)
    assert not finished(tmp_path / "missing.json")
