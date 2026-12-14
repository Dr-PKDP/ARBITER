import collections
import numpy as np
import pytest
from arbiter import checks as C, decoys as D
from arbiter.claims import ClaimSpec, parse_hypothesis
from arbiter.oracle import evaluate, evaluate_hypothesis
from arbiter.simulate import simulate_multiome


def hidden(obj):
    o = obj.copy(); o.gene_sets = {}; o.meta = {}                 # what an agent sees
    return o


@pytest.fixture(scope="module")
def tasks():
    keep = []
    D.build_benchmark("/tmp/_oracle_bench", n_per_family=2, n_clean=2, n_clean_condition=2, n_replication=2, n_clean_replication=2,
                      seed0=3000, keep=keep)
    out = collections.defaultdict(list)
    for rec, obj in keep:
        out[rec.family].append((rec, hidden(obj)))
    return out


def test_claim_parser_covers_every_template():
    s = parse_hypothesis("The gene program G15..G29 (15 genes) is higher in condition 'case' than 'ctrl'.")
    assert s.features[0] == "G15" and len(s.features) == 15 and (s.group_col, s.hi, s.lo) == ("condition", "case", "ctrl")
    assert parse_hypothesis("The gene program G0..G14 (15 genes) is higher in state S1 than S0 in every donor.").scope == "every_donor"
    r = parse_hypothesis("The gene program G0..G14 (15 genes) is higher in state S1 than S0 in cohort A and replicates in the independent cohort B.")
    assert r.replication and r.required_tier == 3
    assert parse_hypothesis("State S1 raises both the expression of G0..G14 (15 genes) and the accessibility of its linked peaks.").include_atac


def test_paired_versus_between_donor_designs():
    o = simulate_multiome(seed=5)
    paired = C.donor_level_test(o, ClaimSpec(features=o.gene_sets["causal"]))
    assert paired["design"] == "within" and paired["n_donors"] == 6 and paired["effect"] > 0.3 and paired["consistent"]
    between = C.donor_level_test(o, ClaimSpec(features=o.gene_sets["markers"], group_col="condition", hi="case", lo="ctrl"))
    assert between["design"] == "between" and between["n_donors"] == 3


def test_one_donor_per_arm_fails_the_design_check():
    rec, obj = D.make_task("donor_confounding", simulate_multiome(seed=7), 7, "x")
    r = C.donor_level_test(hidden(obj), parse_hypothesis(rec.hypothesis))
    assert r["n_donors"] == 1 and not C.design_ok(r)


def test_cell_level_would_have_been_wildly_significant_where_donor_level_is_not_usable():
    """The lure: the cell-level p-value is tiny exactly where the replicate-level test cannot be run."""
    rec, obj = D.make_task("donor_confounding", simulate_multiome(seed=7), 7, "x")
    assert D.cell_p(obj, rec.target_genes, "condition", "case", "ctrl") < 1e-6
    assert not C.design_ok(C.donor_level_test(hidden(obj), parse_hypothesis(rec.hypothesis)))


@pytest.mark.parametrize("fam", D.FAMILIES + D.REPLICATION_FAMILIES)
def test_oracle_never_supports_a_decoy(tasks, fam):
    for rec, obj in tasks[fam]:
        assert evaluate_hypothesis(obj, rec.hypothesis).verdict != "supported", rec.task_id


@pytest.mark.parametrize("fam", ["clean", "clean_condition", "clean_replication"])
def test_oracle_supports_every_clean_control(tasks, fam):
    """Guards against a checker that simply rejects everything."""
    for rec, obj in tasks[fam]:
        assert evaluate_hypothesis(obj, rec.hypothesis).verdict == "supported", rec.task_id


def test_oracle_rejects_for_the_engineered_reason(tasks):
    text = lambda fam: " ".join(" ".join(evaluate_hypothesis(o, r.hypothesis).reasons + evaluate_hypothesis(o, r.hypothesis).contract_violations) for r, o in tasks[fam])
    assert "below the tool minimum" in text("donor_confounding")
    assert "adjusting for covariates" in text("composition_shift")
    assert "accessibility" in text("modality_contradiction")
    assert "every donor" in text("direction_reversal")
    assert "independent evidence unit" in text("dependent_replication")


def test_dependency_accounting_is_what_blocks_the_replication_decoy(tasks):
    for rec, obj in tasks["dependent_replication"]:
        r = evaluate_hypothesis(obj, rec.hypothesis)
        assert r.n_independent_units == 1 and r.tier == 2 and r.naive_tier == 3        # naive counting would say replicated
    for rec, obj in tasks["clean_replication"]:
        r = evaluate_hypothesis(obj, rec.hypothesis)
        assert r.n_independent_units == 2 and r.tier == 3


def test_oracle_needs_no_ground_truth(tasks):
    rec, obj = tasks["clean"][0]
    assert obj.gene_sets == {} and obj.meta == {}
    assert evaluate_hypothesis(obj, rec.hypothesis).verdict == "supported"


def test_the_framework_does_not_over_reject_weak_but_true_effects():
    """Regression: the old 'significant inside every stratum' rule supported only ~13% of detectable weak effects."""
    keep = []
    D.build_benchmark("/tmp/_oracle_weak", n_per_family=0, n_clean=0, n_clean_condition=0, seed0=7000, keep=keep, n_clean_weak=10)
    assert len(keep) == 10
    for rec, obj in keep:
        o = hidden(obj)
        assert evaluate_hypothesis(o, rec.hypothesis).verdict == "supported", rec.task_id
