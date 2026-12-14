import json, os, subprocess, textwrap, time
from pathlib import Path
import pytest
from arbiter import confirm as C, model_fetch as M

ROOT = Path(__file__).resolve().parent.parent
SMALL = dict(n_per_family=1, n_clean=1, n_clean_condition=1, n_replication=1, n_clean_replication=1, n_clean_weak=1)


def test_task_counts_match_the_known_designs():
    assert C.n_tasks(dict(n_per_family=8, n_clean=10, n_clean_condition=10, n_replication=8, n_clean_replication=8, n_clean_weak=8)) == 84
    assert C.n_tasks(C.COUNTS) == 100


def test_the_chosen_seed_is_disjoint_from_development_and_an_overlapping_one_is_refused(tmp_path):
    assert C.check_disjoint(20261006) == []
    assert C.check_disjoint(1050)
    with pytest.raises(ValueError):
        C.build(tmp_path / "b", 1050, SMALL)


def test_build_writes_a_record_with_the_manifest_hash_and_refuses_to_run_twice(tmp_path):
    info = C.build(tmp_path / "b", 20261006, SMALL)
    rec = json.loads((tmp_path / "b" / "CONFIRMATORY_BUILD.json").read_text())
    assert rec["seed0"] == 20261006 and rec["manifest_sha256"] == info["manifest_sha256"] and rec["n_tasks"] == C.n_tasks(SMALL)
    with pytest.raises(FileExistsError):
        C.build(tmp_path / "b", 20261006, SMALL)


def test_models_without_a_pre_verified_commit_are_accepted_and_locked_separately():
    assert M.check_prefix("abc123", None) and not M.check_prefix("", None)
    assert M.CANDIDATES["gpt-oss-20b"]["lock"] == "models_extra.lock.json"
    assert all(M.CANDIDATES[k]["lock"] == "models.lock.json" for k in M.DEFAULT_MODELS)
    assert "gpt-oss-20b" not in M.DEFAULT_MODELS                       # extras are only downloaded when named


def test_serving_config_contains_every_candidate():
    cfg = json.loads((ROOT / "configs" / "serving.json").read_text())
    assert set(M.CANDIDATES) <= set(cfg) and cfg["deepseek-r1-qwen3-8b"]["extra"][0] == "--reasoning-parser"


# ---- the session cleaner: tested against a fake tmux, with a genuinely busy session and sessions from other projects
def test_cleanup_kills_only_idle_arbiter_sessions(tmp_path):
    busy = subprocess.Popen(["bash", "-c", "sleep 60 & wait"])           # a shell with a child process
    idle = subprocess.Popen(["sleep", "60"])                             # a process with no children
    time.sleep(0.5)
    log = tmp_path / "tmux.log"
    fake = tmp_path / "bin" / "tmux"; fake.parent.mkdir()
    fake.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> {log}
        case "$1" in
          ls) printf '%s\\n' arbiter_busy arbiter_idle fmcl4_rest raresynth_run ;;
          list-panes) case "$3" in arbiter_busy) echo {busy.pid} ;; arbiter_idle) echo {idle.pid} ;; esac ;;
          kill-session) : ;;
        esac
        """))
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}"}
    try:
        dry = subprocess.run(["bash", str(ROOT / "scripts" / "11_cleanup_idle_sessions.sh")], env=env, capture_output=True, text=True)
        assert "BUSY   arbiter_busy" in dry.stdout and "idle   arbiter_idle" in dry.stdout and "kill-session" not in log.read_text()
        run = subprocess.run(["bash", str(ROOT / "scripts" / "11_cleanup_idle_sessions.sh"), "--kill"], env=env, capture_output=True, text=True)
        killed = [l for l in log.read_text().splitlines() if l.startswith("kill-session")]
        assert killed == ["kill-session -t arbiter_idle"], killed          # busy session and other projects untouched
        assert "fmcl4_rest" not in run.stdout and "raresynth_run" not in run.stdout
        keep = subprocess.run(["bash", str(ROOT / "scripts" / "11_cleanup_idle_sessions.sh"), "--kill", "--keep=arbiter_idle"], env=env, capture_output=True, text=True)
        assert "keep   arbiter_idle" in keep.stdout
    finally:
        busy.kill(); idle.kill()


def test_cleanup_script_never_uses_pkill_or_touches_other_names():
    lines = (ROOT / "scripts" / "11_cleanup_idle_sessions.sh").read_text().splitlines()
    code = "\n".join(l for l in lines if not l.lstrip().startswith("#"))          # commands only, not comments
    assert "pkill" not in code and "killall" not in code and "grep '^arbiter_'" in code
