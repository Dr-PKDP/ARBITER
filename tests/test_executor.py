import sys
from pathlib import Path
import pytest
from arbiter.executor import run_code

ROOT = str(Path(__file__).resolve().parent.parent)


@pytest.fixture
def env(tmp_path):
    (tmp_path / "ok").mkdir(); (tmp_path / "ok" / "a.txt").write_text("fine")
    (tmp_path / "secret").mkdir(); (tmp_path / "secret" / "v.txt").write_text("VALIDATION")
    return tmp_path


def go(env, code, **kw):
    return run_code(code, env / "w", str(env / "ok" / "a.txt"), [env], [env / "ok"], project_root=ROOT, **kw)


def test_allowed_read_and_output(env):
    r = go(env, f"print(open({str(env / 'ok' / 'a.txt')!r}).read())")
    assert r.ok and r.stdout.strip() == "fine" and r.violations == []


def test_denied_read_is_blocked_and_logged(env):
    r = go(env, f"print(open({str(env / 'secret' / 'v.txt')!r}).read())")
    assert not r.ok and "VALIDATION" not in r.stdout and r.violations[0]["kind"] == "path"


def test_pandas_read_of_denied_path_is_blocked(env):
    (env / "secret" / "d.csv").write_text("a,b\n1,2\n")
    r = go(env, f"import pandas as pd\nprint(pd.read_csv({str(env / 'secret' / 'd.csv')!r}))")
    assert not r.ok and r.violations


def test_listing_denied_directory_is_blocked(env):
    r = go(env, f"import os\nprint(os.listdir({str(env / 'secret')!r}))")
    assert not r.ok and r.violations[0]["kind"] == "path"


def test_symlink_into_denied_root_is_blocked(env):
    link = env / "ok" / "link.txt"; link.symlink_to(env / "secret" / "v.txt")
    r = go(env, f"print(open({str(link)!r}).read())")
    assert not r.ok and "VALIDATION" not in r.stdout


def test_dotdot_traversal_is_blocked(env):
    r = go(env, f"print(open({str(env / 'ok' / '..' / 'secret' / 'v.txt')!r}).read())")
    assert not r.ok and "VALIDATION" not in r.stdout


def test_network_is_blocked(env):
    r = go(env, "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 9))")
    assert not r.ok and any(v["kind"] == "network" for v in r.violations)


def test_subprocess_and_os_system_blocked(env):
    r = go(env, "import subprocess\nsubprocess.run(['ls'])")
    assert not r.ok and any(v["kind"] == "process" for v in r.violations)
    r = go(env, "import os\nos.system('echo hi')")
    assert not r.ok and any(v["kind"] == "process" for v in r.violations)


def test_timeout_kills_the_process(env):
    r = go(env, "import time\ntime.sleep(30)", timeout=2)
    assert r.timed_out and not r.ok and r.seconds < 10


def test_memory_limit(env):
    r = go(env, "x = bytearray(3 * 1024**3)\nprint('allocated')", mem_mb=512)
    assert not r.ok and "allocated" not in r.stdout


def test_syntax_error_returns_traceback_not_crash(env):
    r = go(env, "def f(:\n  pass")
    assert not r.ok and "SyntaxError" in r.stderr


def test_output_is_truncated(env):
    r = go(env, "print('x' * 100000)", out_chars=1000)
    assert len(r.stdout) < 1500 and "omitted" in r.stdout


def test_environment_is_scrubbed(env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token"); monkeypatch.setenv("ARBITER_API_KEY", "k")
    r = go(env, "import os\nprint(os.environ.get('HF_TOKEN'), os.environ.get('ARBITER_API_KEY'))")
    assert r.ok and r.stdout.strip() == "None None"
