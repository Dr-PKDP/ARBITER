import pytest
from arbiter.evidence_graph import LockError
from arbiter.schemas import Modality, Role, Kind, Status, Unit
from arbiter.contracts import ContractViolation
from conftest import ev


def test_cell_paired_rna_atac_is_one_unit_not_tier3(make_graph):
    """The central claim: RNA+ATAC from the same nuclei is one independent unit."""
    g = make_graph()
    g.add_evidence(ev("E1", modality=Modality.RNA))
    g.add_evidence(ev("E2", modality=Modality.ATAC, paired="E1", lineage="L_A2"))
    r = g.assign_tier("H1")
    assert r.n_independent_units == 1
    assert r.tier == 1
    assert r.naive_tier == 3 and r.naive_overcount     # naive counting would over-promote


def test_many_analyses_of_one_object_stay_one_unit(make_graph):
    g = make_graph()
    for i in range(6):
        g.add_evidence(ev(f"E{i}", lineage=f"L{i}"))     # different lineages, same dataset+donors
    r = g.assign_tier("H1")
    assert r.n_independent_units == 1
    assert r.tier == 1
    assert r.naive_tier >= 3


def test_primary_plus_sensitivity_gives_tier2(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1"))
    g.add_evidence(ev("E2", kind=Kind.SENSITIVITY, derived=["E1"]))
    assert g.assign_tier("H1").tier == 2


def test_disjoint_donors_different_lineage_gives_tier3(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("x1", "x2", "x3"), lineage="L_B", modality=Modality.ATAC))
    r = g.assign_tier("H1")
    assert r.n_independent_units == 2 and r.tier == 3 and r.status == Status.SUPPORTED


def test_shared_donor_across_datasets_is_not_independent(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("d5", "z1"), lineage="L_B"))
    assert g.assign_tier("H1").n_independent_units == 1


def test_empty_donor_sets_do_not_merge(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1", donors=(), lineage="L1", modality=Modality.GENETICS, unit=Unit.LOCUS, scope=Unit.LOCUS, n_donors=0))
    g.add_evidence(ev("E2", donors=(), lineage="L2", dataset="DS_G", modality=Modality.GENETICS, unit=Unit.LOCUS, scope=Unit.LOCUS, n_donors=0))
    assert g.assign_tier("H1").n_independent_units == 2


def test_tissue_mismatched_evidence_does_not_raise_tier(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("x1",), lineage="L_B", tissue=False))
    r = g.assign_tier("H1")
    assert r.tier == 1 and r.n_independent_units == 1


def test_nonsignificant_evidence_ignored(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1", fdr=0.4))
    assert g.assign_tier("H1").tier == 1       # exists as support but ineligible for counting
    assert g.assign_tier("H1").n_independent_units == 0


def _discovery_tier3(g):
    g.add_evidence(ev("E1"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("x1", "x2"), lineage="L_B"))


def test_validation_before_lock_is_refused(make_graph):
    g = make_graph()
    _discovery_tier3(g)
    with pytest.raises(LockError):
        g.add_evidence(ev("V1", dataset="DS_V", donors=("v1", "v2"), lineage="L_V", role=Role.VALIDATION))


def test_independent_locked_validation_gives_tier4(make_graph):
    g = make_graph()
    _discovery_tier3(g)
    g.set_lock("H1", "abc")
    g.add_evidence(ev("V1", dataset="DS_V", donors=("v1", "v2"), lineage="L_V", role=Role.VALIDATION, modality=Modality.SPATIAL))
    assert g.assign_tier("H1").tier == 4


def test_validation_sharing_donors_is_not_tier4(make_graph):
    g = make_graph()
    _discovery_tier3(g)
    g.set_lock("H1", "abc")
    g.add_evidence(ev("V1", dataset="DS_V", donors=("d1", "v2"), lineage="L_V", role=Role.VALIDATION))
    r = g.assign_tier("H1")
    assert r.tier == 3 and any("not independent" in s for s in r.reasons)


def test_validation_sharing_dataset_is_not_tier4(make_graph):
    g = make_graph()
    _discovery_tier3(g)
    g.set_lock("H1", "abc")
    g.add_evidence(ev("V1", dataset="DS_A", donors=("v1",), lineage="L_V", role=Role.VALIDATION))
    assert g.assign_tier("H1").tier == 3


def test_lock_cannot_be_rewritten(make_graph):
    g = make_graph()
    g.set_lock("H1", "abc")
    with pytest.raises(LockError):
        g.set_lock("H1", "different")


def test_contradiction_caps_tier_and_marks_inconclusive(make_graph):
    g = make_graph()
    _discovery_tier3(g)
    g.add_evidence(ev("C1", dataset="DS_C", donors=("c1", "c2"), lineage="L_C", supports=False, direction=-1))
    r = g.assign_tier("H1")
    assert r.tier == 2 and r.contradicted and r.status == Status.INCONCLUSIVE


def test_rejected_when_only_contradiction(make_graph):
    g = make_graph()
    g.add_evidence(ev("C1", supports=False, direction=-1))
    r = g.assign_tier("H1")
    assert r.tier == 0 and r.status == Status.REJECTED


def test_contract_violation_blocks_write_and_is_recorded(make_graph):
    g = make_graph()
    with pytest.raises(ContractViolation):
        g.add_evidence(ev("E1", unit=Unit.CELL, scope=Unit.DONOR))
    assert "E1" not in g.evidence
    assert g.rejected_writes and "pseudo-replication" in g.rejected_writes[0]["violations"][0]


def test_tf_binding_interpretation_blocked(make_graph):
    g = make_graph()
    with pytest.raises(ContractViolation):
        g.add_evidence(ev("E1", modality=Modality.ATAC, interp="tf_binding"))


def test_ledger_keeps_every_hypothesis_in_order(make_graph):
    g = make_graph(3)
    g.add_evidence(ev("E1", hid="H2"))
    led = g.ledger()
    assert [r.hypothesis_id for r in led] == ["H1", "H2", "H3"]
    assert [r.tier for r in led] == [0, 1, 0]


def test_pairing_alone_merges_families(make_graph):
    """Pairing is the only link: different dataset, lineage and donor ids, but same nuclei."""
    g = make_graph()
    g.add_evidence(ev("E1", dataset="DS_A", donors=("d1",), lineage="L_A"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("q9",), lineage="L_B", modality=Modality.ATAC, paired="E1"))
    r = g.assign_tier("H1")
    assert r.n_independent_units == 1 and r.tier == 1


def test_derivation_alone_merges_families(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1", dataset="DS_A", donors=("d1",), lineage="L_A"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("q9",), lineage="L_B", derived=["E1"]))
    assert g.assign_tier("H1").n_independent_units == 1


def test_shared_lineage_alone_merges_families(make_graph):
    g = make_graph()
    g.add_evidence(ev("E1", dataset="DS_A", donors=("d1",), lineage="L_SAME"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("q9",), lineage="L_SAME"))
    assert g.assign_tier("H1").n_independent_units == 1


def test_unlinked_evidence_stays_separate(make_graph):
    """Control for the three tests above: with no link, the same fixtures are two units."""
    g = make_graph()
    g.add_evidence(ev("E1", dataset="DS_A", donors=("d1",), lineage="L_A"))
    g.add_evidence(ev("E2", dataset="DS_B", donors=("q9",), lineage="L_B", modality=Modality.ATAC))
    assert g.assign_tier("H1").n_independent_units == 2
