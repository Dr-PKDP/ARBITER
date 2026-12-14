import json
import numpy as np
from arbiter import checks as C, decoys as D, freeze, systems
from arbiter.claims import parse_hypothesis
from arbiter.simulate import simulate_multiome


def hidden(o):
    o = o.copy(); o.gene_sets = {}; o.meta = {}; return o


def test_covariate_adjustment_removes_a_pure_composition_difference():
    rec, obj = D.make_task("composition_shift", simulate_multiome(seed=21), 21, "x")
    spec = parse_hypothesis(rec.hypothesis)
    raw = C.donor_level_test(hidden(obj), spec)
    st = C.stratified(hidden(obj), spec)
    assert raw["p"] <= 0.05 and raw["effect"] > 0           # a donor-level test on the whole object IS fooled
    assert not st["pass"]                                   # the adjusted test is not


def test_covariate_adjustment_keeps_a_real_within_level_effect():
    rec, obj = D.make_task("clean_condition", simulate_multiome(seed=22, condition_effect=1.0), 22, "x")
    st = C.stratified(hidden(obj), parse_hypothesis(rec.hypothesis))
    assert st["pass"] and not st["opposite"]


def test_adjusted_check_is_not_stricter_than_the_primary_test_on_weak_effects():
    ok = 0
    for seed in range(600, 640):
        o = simulate_multiome(seed=seed, **D.WEAK)
        try:
            rec, obj = D.make_task("clean_weak", o, seed, "w")
        except D.DecoyFailure:
            continue                                       # not donor-detectable: not a valid control
        ok += C.stratified(hidden(obj), parse_hypothesis(rec.hypothesis))["pass"]
    assert ok >= 30                                        # of ~37 valid weak tasks; the old rule gave ~5


def _bench(tmp_path):
    D.build_benchmark(tmp_path / "b", n_per_family=1, n_clean=1, n_clean_condition=1, seed0=1)
    return tmp_path / "b"


def test_freeze_manifest_is_deterministic_and_detects_a_changed_prompt(tmp_path, monkeypatch):
    b = _bench(tmp_path)
    a = freeze.collect(b, models_dir=tmp_path / "nomodels"); a2 = freeze.collect(b, models_dir=tmp_path / "nomodels")
    assert a == a2 and a["prompts"]["coord_synth"]
    f = tmp_path / "freeze.json"; f.write_text(json.dumps(a))
    assert freeze.main(["--bench", str(b), "--verify", str(f), "--models-dir", str(tmp_path / "nomodels")]) == 0
    monkeypatch.setattr(systems, "COORD_SYNTH", systems.COORD_SYNTH + " Be careful.")
    assert freeze.main(["--bench", str(b), "--verify", str(f), "--models-dir", str(tmp_path / "nomodels")]) == 1
    assert "prompts.coord_synth" in freeze.diff(a, freeze.collect(b, models_dir=tmp_path / "nomodels"))["changed"]


def test_freeze_detects_a_changed_benchmark(tmp_path):
    b = _bench(tmp_path); a = freeze.collect(b, models_dir=tmp_path / "x")
    m = b / "manifest.json"; m.write_text(m.read_text().replace("support", "SUPPORT", 1))
    assert "benchmark_manifest" in freeze.diff(a, freeze.collect(b, models_dir=tmp_path / "x"))["changed"]


def test_a_new_file_is_allowed_but_a_changed_or_removed_file_breaks_the_freeze(tmp_path):
    root = tmp_path / "pkg"; (root / "arbiter").mkdir(parents=True); (root / "scripts").mkdir(); (root / "configs").mkdir()
    (root / "arbiter" / "a.py").write_text("x = 1"); (root / "scripts" / "s.sh").write_text("echo hi"); (root / "configs" / "serving.json").write_text("{}")
    b = _bench(tmp_path)
    rec = freeze.collect(b, root=root, models_dir=tmp_path / "x")
    (root / "arbiter" / "heldout.py").write_text("y = 2")                                   # a later, additional module
    d = freeze.diff(rec, freeze.collect(b, root=root, models_dir=tmp_path / "x"))
    assert d["added"] == ["code_files.heldout.py"] and not d["changed"] and not d["removed"]
    (root / "arbiter" / "a.py").write_text("x = 99")
    assert freeze.diff(rec, freeze.collect(b, root=root, models_dir=tmp_path / "x"))["changed"] == ["code_files.a.py"]
    (root / "arbiter" / "a.py").unlink()
    assert "code_files.a.py" in freeze.diff(rec, freeze.collect(b, root=root, models_dir=tmp_path / "x"))["removed"]


def test_generation_configs_and_lock_files_are_hashed(tmp_path):
    md = tmp_path / "models"; (md / "m1").mkdir(parents=True); (md / "m1" / "generation_config.json").write_text('{"top_k": 20}')
    (md / "models.lock.json").write_text("{}"); b = _bench(tmp_path)
    c = freeze.collect(b, models_dir=md)
    assert list(c["generation_configs"]) == ["m1"] and list(c["lock_files"]) == ["models.lock.json"]
    (md / "m1" / "generation_config.json").write_text('{"top_k": 40}')
    assert "generation_configs.m1" in freeze.diff(c, freeze.collect(b, models_dir=md))["changed"]


def test_an_old_format_manifest_is_still_verifiable(tmp_path):
    """The development manifest was written before lock files were listed; it must still verify."""
    b = _bench(tmp_path); md = tmp_path / "m"; md.mkdir(); (md / "models.lock.json").write_text("{}")
    cur = freeze.collect(b, models_dir=md)
    old = {"prompts": cur["prompts"], "parameters": cur["parameters"], "benchmark_manifest": cur["benchmark_manifest"],
           "serving_config": cur["serving_config"], "code_files": cur["code_files"], "code_combined": "x",
           "model_weights_lock_sha256": cur["lock_files"]["models.lock.json"], "model_weights": {"a": 1}}
    d0 = freeze.diff(old, cur)
    assert not d0["changed"] and not d0["removed"]
    (md / "models.lock.json").write_text('{"changed": 1}')
    assert freeze.diff(old, freeze.collect(b, models_dir=md))["changed"] == ["lock_files.models.lock.json"]


def test_compare_lists_what_differs_between_two_manifests():
    a = {"code_files": {"x.py": "1", "y.py": "2"}, "prompts": {}, "parameters": {}}
    b = {"code_files": {"x.py": "1", "y.py": "3", "z.py": "4"}, "prompts": {}, "parameters": {}}
    assert freeze.compare_manifests(a, b) == {"changed": ["code_files.y.py"], "removed": [], "added": ["code_files.z.py"]}
