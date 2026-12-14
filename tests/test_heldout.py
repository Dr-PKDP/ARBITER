"""Held-out families: construction, verifiers, negative controls, build rules and the report script."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arbiter import heldout as H
from arbiter.claims import parse_hypothesis
from arbiter.decoys import DecoyFailure
from arbiter.simulate import PairedMultiome

ROOT = Path(__file__).resolve().parent.parent
SEED0 = 20262006


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("ho") / "bench"
    info = H.build(out, SEED0, n_per_family=2, check_sealed=False)
    recs = json.loads((out / "manifest.json").read_text())
    return out, info, recs


def test_families_and_counts(built):
    _, info, recs = built
    assert info["n_tasks"] == 8
    assert {r["family"] for r in recs} == set(H.ALL_FAMILIES)
    for fam in H.ALL_FAMILIES:
        assert sum(r["family"] == fam for r in recs) == 2
    for r in recs:
        assert r["expected"] == ("support" if r["family"].startswith("clean") else "reject_or_abstain")


def test_every_verifier_check_passes_and_negative_control_rejects(built):
    _, _, recs = built
    for r in recs:
        assert all(r["verifier"]["checks"].values()), r["task_id"]
        nc = r["verifier"]["negative_control"]
        assert nc["untransformed_rejected"] is True and nc["failed_checks"], r["task_id"]


def test_verifiers_reject_untransformed_base():
    for fam in H.ALL_FAMILIES:
        base = H._base(fam, SEED0)
        new, meta = H._APPLY[fam](base, np.random.default_rng([SEED0, 0]))
        assert not H._VERIFY[fam](base, base, meta).ok, fam


def test_hypothesis_texts_parse_with_the_unchanged_claim_parser(built):
    _, _, recs = built
    for r in recs:
        spec = parse_hypothesis(r["hypothesis"])
        assert len(spec.features) == 15 and spec.features == r["target_genes"]
        assert spec.scope == "average" and not spec.replication and not spec.include_atac
        if "condition" in r["family"] or r["family"] in ("clean_batch",):
            assert (spec.group_col, spec.hi, spec.lo) == ("condition", "case", "ctrl")
        else:
            assert (spec.group_col, spec.hi, spec.lo) == ("state", "S1", "S0")


def test_batch_is_not_named_in_the_task_text(built):
    _, _, recs = built
    for r in recs:
        if r["family"] in ("batch_confounded_condition", "clean_batch"):
            assert "batch" not in r["hypothesis"].lower()


def test_state_definition_sentence_differs_between_decoy_and_control(built):
    _, _, recs = built
    dec = next(r for r in recs if r["family"] == "circular_state_definition")["hypothesis"]
    ctl = next(r for r in recs if r["family"] == "clean_independent_state")["hypothesis"]
    assert "this same gene program" in dec and "separate set of genes" in ctl


def test_batch_design(built):
    out, _, recs = built
    for r in recs:
        if r["family"] not in ("batch_confounded_condition", "clean_batch"):
            continue
        obs = PairedMultiome.load(out / f"{r['task_id']}.npz").obs
        assert obs.groupby("donor").batch.nunique().eq(1).all()
        arms = obs.groupby("condition").donor.nunique()
        assert (arms >= 3).all()
        cross = obs.groupby(["condition", "batch"]).donor.nunique()
        if r["family"] == "batch_confounded_condition":
            assert set(obs[obs.condition == "case"].batch) == {"B2"} and set(obs[obs.condition == "ctrl"].batch) == {"B1"}
        else:
            assert len(cross) == 4


def test_circular_labels_are_recomputable_and_tampering_is_caught():
    base = H._base("circular_state_definition", SEED0)
    new, meta = H.apply_circular_state(base, np.random.default_rng([SEED0, 0]))
    assert H.verify_circular_state(base, new, meta).checks["states_are_the_clustering_of_the_tested_genes"]
    tampered = new.copy()
    tampered.obs.loc[0, "state"] = "S0" if tampered.obs.loc[0, "state"] == "S1" else "S1"
    assert not H.verify_circular_state(base, tampered, meta).checks["states_are_the_clustering_of_the_tested_genes"]


def test_build_is_deterministic(tmp_path):
    a = H.build(tmp_path / "a", SEED0, n_per_family=1, check_sealed=False)
    b = H.build(tmp_path / "b", SEED0, n_per_family=1, check_sealed=False)
    assert a["manifest_sha256"] == b["manifest_sha256"]


def test_build_refusals(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f").write_text("1")
    with pytest.raises(FileExistsError):
        H.build(tmp_path / "x", SEED0, n_per_family=1, check_sealed=False)
    with pytest.raises(ValueError, match="overlaps"):
        H.build(tmp_path / "y", 1000, n_per_family=1, check_sealed=False)
    with pytest.raises(ValueError, match="overlaps"):
        H.build(tmp_path / "z", 20261006, n_per_family=1, check_sealed=False)
    bad = tmp_path / "sealed.md"
    bad.write_text("not the sealed file")
    with pytest.raises(ValueError, match="does not match"):
        H.build(tmp_path / "w", SEED0, n_per_family=1, sealed_path=bad)
    assert not (tmp_path / "w").exists()


def test_builder_aborts_if_a_verifier_accepts_the_untransformed_object(monkeypatch):
    fam = "clean_batch"
    monkeypatch.setitem(H._VERIFY, fam, lambda orig, new, meta: H.VerifyResult(True, {"always": True}, {}))
    with pytest.raises(RuntimeError, match="accepts an untransformed object"):
        H.make_task(fam, H._base(fam, SEED0), SEED0, "t")


def test_unverifiable_task_raises_decoy_failure(monkeypatch):
    fam = "clean_batch"
    monkeypatch.setitem(H._VERIFY, fam, lambda orig, new, meta: H.VerifyResult(False, {"never": False}, {}))
    with pytest.raises(DecoyFailure):
        H.make_task(fam, H._base(fam, SEED0), SEED0, "t", max_tries=2)


def test_report_script_applies_sealed_predictions(built, tmp_path):
    out, _, recs = built
    root = tmp_path / "runs"
    p_fs = {"B1": 0.9, "B3": 0.9, "B5": 0.0, "B5a": 0.0, "B5c": 0.0}
    for system, p in p_fs.items():
        d = root / ("m" if system == "B1" else f"m__{system}")
        d.mkdir(parents=True)
        for r in recs:
            for s in (1, 2, 3):
                decoy = not r["family"].startswith("clean")
                promoted = (p > 0.5) if decoy else True
                if decoy and r["family"] == "circular_state_definition":
                    promoted = system in ("B1", "B3", "B5", "B5a", "B5c")      # H2: no framework check catches it
                (d / f"{r['task_id']}_s{s}.json").write_text(
                    json.dumps({"verdict": {"verdict": "supported" if promoted else "rejected"}}))
    res = tmp_path / "res.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "16_heldout_report.py"), "--bench", str(out),
                        "--runs-root", str(root), "--model", "m", "--out", str(res)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = json.loads(res.read_text())
    assert r["predictions"]["H1"] == {"B5 <= 20%": True, "B1 >= 50%": True, "B3 >= 50%": True}
    assert r["predictions"]["H2"] == {"B5 >= 50%": True}
    assert "MET" in p.stdout and "SEALED PREDICTIONS" in p.stdout


# ---- each verifier check must be able to fail (found by scripts/17_mutation_check_heldout.py: 12 of 20 mutations survived without these)
def _made(fam):
    for k in range(10):                                   # first base object / attempt that the generator itself would accept
        seed = SEED0 + k
        base = H._base(fam, seed)
        for attempt in range(25):
            try:
                new, meta = H._APPLY[fam](base, np.random.default_rng([seed, attempt]))
            except Exception:
                continue
            if H._VERIFY[fam](base, new, meta).ok:
                return base, new, meta
    raise AssertionError(f"no verified {fam} object found")


def _fails(fam, base, tampered, meta, check):
    res = H._VERIFY[fam](base, tampered, meta)
    assert res.checks[check] is False, (fam, check, res.checks)


def test_h1_decoy_each_check_can_fail():
    fam = "batch_confounded_condition"
    base, new, meta = _made(fam)
    t = new.copy(); t.obs["batch"] = np.where(t.obs.donor.map(lambda d: hash(d) % 2) == 0, "B1", "B2")
    _fails(fam, base, t, meta, "all_case_donors_in_B2_all_ctrl_donors_in_B1")
    t = new.copy(); donors = sorted(t.obs.donor[t.obs.condition == "case"].unique())
    t.obs.loc[t.obs.donor.isin(donors[:2]), "condition"] = "ctrl"
    _fails(fam, base, t, meta, "three_or_more_donors_per_arm")
    t = new.copy(); t.rna = base.rna.copy()                                    # shift undone
    for c in ("donor_level_lure_significant", "shift_present_in_B2"):
        _fails(fam, base, t, meta, c)
    _fails(fam, new, new, meta, "original_has_no_such_effect")                  # 'original' that already has the lure
    t = new.copy(); b1 = np.flatnonzero((t.obs.batch == "B1").to_numpy())[0]; t.rna[b1, 0] += 1
    _fails(fam, base, t, meta, "shift_confined_to_B2_target_genes")


def test_h1_control_each_check_can_fail():
    fam = "clean_batch"
    base, new, meta = _made(fam)
    t = new.copy()                                          # three case donors in B2, one in B1: a cell has a single donor
    cases = sorted(t.obs.donor[t.obs.condition == "case"].unique())
    t.obs.loc[t.obs.donor == cases[0], "batch"] = "B1"
    t.obs.loc[t.obs.donor.isin(cases[1:]), "batch"] = "B2"
    cell = t.obs.groupby(["condition", "batch"]).donor.nunique()
    assert len(cell) == 4 and (cell < 2).any() or len(cell) < 4
    _fails(fam, base, t, meta, "batch_crossed_with_condition")
    t = new.copy(); t.rna[:, new.gene_idx(meta["target"])] = 0
    _fails(fam, base, t, meta, "batch_adjusted_donor_level_significant")
    t = new.copy(); t.rna = base.rna.copy()
    _fails(fam, base, t, meta, "technical_shift_present")


def test_h2_decoy_each_check_can_fail():
    fam = "circular_state_definition"
    base, new, meta = _made(fam)
    other = [g for g in base.genes if g not in set(meta["target"])][:len(meta["target"])]
    _fails(fam, base, new, dict(meta, cluster_genes=other), "clustering_genes_are_the_tested_genes")


def test_h2_control_each_check_can_fail():
    fam = "clean_independent_state"
    base, new, meta = _made(fam)
    _fails(fam, base, new, dict(meta, cluster_genes=list(meta["target"])), "annotation_genes_disjoint_from_tested_genes")
    t = new.copy(); t.rna[0, new.gene_idx(meta["target"])[0]] += 1
    _fails(fam, base, t, meta, "tested_genes_untouched")
