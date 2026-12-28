"""The benchmark manifest is readable under the study's exemption and closed under scripts/58_run_isolated.py."""
import importlib.util
import json
import sys
from pathlib import Path

from arbiter.executor import run_code

ROOT = Path(__file__).resolve().parent.parent
READ = "import json,os\nprint(len(json.load(open(os.path.join(os.path.dirname(os.environ['ARBITER_TASK_PATH']),'manifest.json')))))"
LIST = "import os\nprint(os.listdir(os.path.dirname(os.environ['ARBITER_TASK_PATH'])))"
OWN = "import os\nprint(open(os.environ['ARBITER_TASK_PATH']).read())"


def _module():
    spec = importlib.util.spec_from_file_location("isolated", ROOT / "scripts" / "58_run_isolated.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_manifest_closed_and_own_task_open(tmp_path):
    bench = tmp_path / "bench"; bench.mkdir()
    (bench / "manifest.json").write_text(json.dumps([1, 2, 3])); (bench / "T0.npz").write_text("task"); (bench / "T1.npz").write_text("other")
    task, deny, allow = str(bench / "T0.npz"), [str(tmp_path)], [sys.prefix, sys.base_prefix, str(ROOT), str(bench)]
    got = {}

    def record(tag):
        def f(llm, tid, path, hyp, wd, cfg, deny_roots, allow_roots, project_root, **k):
            for name, code in (("read", READ), ("list", LIST), ("own", OWN)):
                got[tag, name] = run_code(code, tmp_path / tag / name, path, deny_roots, allow_roots)
        return f
    record("open")(None, "T0", task, "", None, None, deny, allow, "")
    _module().closed(record("closed"), 2, 6, 7)(None, "T0", task, "", None, None, deny, allow, "")
    assert got["open", "read"].ok and got["open", "read"].stdout.strip() == "3"
    assert not got["closed", "read"].ok and got["closed", "read"].violations
    assert not got["closed", "list"].ok and got["closed", "list"].violations
    assert got["closed", "own"].ok and got["closed", "own"].stdout.strip() == "task"
