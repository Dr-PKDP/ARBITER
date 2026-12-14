import json, os
import pytest
from arbiter.path_broker import PathBroker, AccessDenied, verify_log, scan_for_leaks, AuditLog

SPEC = dict(claim="c", predicted_direction=1, endpoint="e", analysis_spec={"a": 1}, transport_rule="t")


@pytest.fixture
def env(tmp_path):
    d, v = tmp_path / "disc", tmp_path / "val"
    d.mkdir(); v.mkdir()
    (d / "a.txt").write_text("discovery")
    (v / "b.txt").write_text("validation")
    t = iter(range(1, 10_000))
    b = PathBroker(d, v, tmp_path / "locks", tmp_path / "audit.jsonl", clock=lambda: float(next(t)))
    return b, d, v, tmp_path


def test_discovery_read_allowed(env):
    b, d, v, _ = env
    assert b.read_text(d / "a.txt", "rna_agent") == "discovery"


def test_validation_read_refused_without_lock(env):
    b, d, v, _ = env
    with pytest.raises(AccessDenied):
        b.read_text(v / "b.txt", "rna_agent", hyp_id="H1")
    with pytest.raises(AccessDenied):
        b.read_text(v / "b.txt", "rna_agent")


def test_validation_read_allowed_after_lock(env):
    b, d, v, _ = env
    b.register_lock("H1", SPEC)
    assert b.read_text(v / "b.txt", "val_runner", hyp_id="H1") == "validation"
    ok, issues = verify_log(b.log.path)
    assert ok, issues


def test_lock_for_other_hypothesis_does_not_open_validation(env):
    b, d, v, _ = env
    b.register_lock("H1", SPEC)
    with pytest.raises(AccessDenied):
        b.read_text(v / "b.txt", "val_runner", hyp_id="H2")


def test_lock_cannot_be_rewritten(env):
    b, *_ = env
    b.register_lock("H1", SPEC)
    with pytest.raises(AccessDenied):
        b.register_lock("H1", {**SPEC, "endpoint": "changed after seeing data"})


def test_incomplete_lock_spec_rejected(env):
    b, *_ = env
    with pytest.raises(ValueError):
        b.register_lock("H1", {"claim": "c"})


def test_tampered_lock_file_refuses_access(env):
    b, d, v, tmp = env
    b.register_lock("H1", SPEC)
    p = tmp / "locks" / "H1.lock.json"
    data = json.loads(p.read_text())
    data["spec"]["endpoint"] = "edited"
    p.write_text(json.dumps(data))
    with pytest.raises(AccessDenied):
        b.read_text(v / "b.txt", "val_runner", hyp_id="H1")


def test_symlink_escape_into_validation_is_refused(env):
    b, d, v, _ = env
    os.symlink(v / "b.txt", d / "innocent.txt")
    with pytest.raises(AccessDenied):
        b.read_text(d / "innocent.txt", "rna_agent", hyp_id=None)


def test_dotdot_traversal_is_refused(env):
    b, d, v, _ = env
    with pytest.raises(AccessDenied):
        b.read_text(d / ".." / "val" / "b.txt", "rna_agent")


def test_outside_path_refused(env):
    b, *_ = env
    with pytest.raises(AccessDenied):
        b.read_text("/etc/hostname", "rna_agent")


def test_refused_reads_are_logged(env):
    b, d, v, _ = env
    with pytest.raises(AccessDenied):
        b.read_text(v / "b.txt", "rna_agent", hyp_id="H1")
    entries = b.log.read()
    assert entries[-1]["granted"] is False and entries[-1]["zone"] == "validation"


# --- planted-leak detection: the Week 1 gate ---------------------------------------

def test_log_verifier_detects_altered_entry(env):
    b, d, v, _ = env
    b.read_text(d / "a.txt", "rna_agent")
    lines = b.log.path.read_text().splitlines()
    e = json.loads(lines[1]); e["actor"] = "someone_else"
    lines[1] = json.dumps(e)
    b.log.path.write_text("\n".join(lines) + "\n")
    ok, issues = verify_log(b.log.path)
    assert not ok and any("altered" in s for s in issues)


def test_log_verifier_detects_deleted_entry(env):
    b, d, v, _ = env
    b.read_text(d / "a.txt", "rna_agent")
    b.read_text(d / "a.txt", "rna_agent")
    lines = b.log.path.read_text().splitlines()
    del lines[1]
    b.log.path.write_text("\n".join(lines) + "\n")
    ok, issues = verify_log(b.log.path)
    assert not ok


def test_log_verifier_detects_read_before_lock(env):
    """Simulate a bypass that wrote a granted validation read into the log before any lock."""
    b, d, v, _ = env
    b.log.append(action="read", actor="rogue", hyp_id="H1", path=str(v / "b.txt"),
                 zone="validation", granted=True, reason="")
    ok, issues = verify_log(b.log.path)
    assert not ok and any("before any lock" in s for s in issues)


def test_leak_scanner_finds_planted_validation_marker(env):
    b, d, v, _ = env
    trajectory = f"Agent note: compared with the spatial cohort in {v}/b.txt and SCP1414 results."
    hits = scan_for_leaks(trajectory, [str(v), "SCP1414", "PRJNA794338"])
    assert str(v) in hits and "SCP1414" in hits and "PRJNA794338" not in hits


def test_leak_scanner_clean_text(env):
    assert scan_for_leaks("RNA differential expression in fibroblasts", ["SCP1414"]) == []
