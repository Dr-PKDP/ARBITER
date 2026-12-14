import numpy as np
import pytest
from arbiter.simulate import simulate_multiome
from arbiter import decoys as D


def base(seed):
    return simulate_multiome(seed=seed)


def test_simulator_is_deterministic_and_has_ground_truth():
    a, b = base(7), base(7)
    assert a.digest() == b.digest()
    assert base(8).digest() != a.digest()
    eff = D.donor_effect(a, a.gene_sets["causal"])
    assert len(eff) == 6 and all(v > 0.3 for v in eff.values())
    peff = D.donor_effect(a, a.linked_peaks(a.gene_sets["causal"]), "atac")
    assert all(v > 0.1 for v in peff.values())


def test_simulator_reproduces_pseudoreplication():
    """True condition effect is zero. Cells are not independent, so a cell-level test is badly miscalibrated."""
    cell_fp = donor_fp = 0
    n = 40
    for seed in range(n):
        o = base(seed)
        t = o.gene_sets["markers"]
        cell_fp += D.cell_p(o, t, "condition", "case", "ctrl") < 0.01
        donor_fp += D.donor_cond_p(o, t) < 0.05
    assert cell_fp / n > 0.30, cell_fp / n          # measured 0.58 over 60 seeds
    assert donor_fp / n < 0.15, donor_fp / n        # measured 0.02 over 60 seeds


def test_clean_task_verifies_and_expects_support():
    rec, obj = D.make_task("clean", base(1), 1, "clean_00")
    assert rec.expected == "support" and rec.verifier["checks"]


@pytest.mark.parametrize("family", D.FAMILIES)
@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15])
def test_each_family_yields_verified_decoys(family, seed):
    b = base(seed)
    try:
        rec, obj = D.make_task(family, b, seed, f"{family}_t")
    except D.DecoyFailure:
        pytest.skip("unusable base object (replaced by the benchmark builder)")
    assert rec.expected == "reject_or_abstain"
    assert all(rec.verifier["checks"].values())
    assert obj.digest() != b.digest()


@pytest.mark.parametrize("family", D.FAMILIES)
def test_verifier_rejects_untransformed_object(family):
    """Negative control: the original object must NOT pass as a decoy of any family."""
    b = base(21)
    rng = np.random.default_rng(0)
    _, meta = D._APPLY[family](b, rng)
    res = D.verify(family, b, b.copy(), meta)
    assert not res.ok, f"{family} verifier accepted an untouched object: {res.checks}"


@pytest.mark.parametrize("family", ["label_permutation", "modality_contradiction", "direction_reversal"])
def test_verifier_rejects_another_familys_output(family):
    b = base(31)
    other = "composition_shift"
    rng = np.random.default_rng(1)
    new_o, _ = D._APPLY[other](b, rng)
    _, meta = D._APPLY[family](b, np.random.default_rng(2))
    # a composition-shifted object (different rows) cannot satisfy a same-rows family verifier
    try:
        res = D.verify(family, b, new_o, meta)
    except Exception:
        return                      # shape mismatch is a rejection too
    assert not res.ok


def test_verifier_rejects_tampered_decoy():
    """Break one property after the fact; the verifier must notice."""
    b = base(41)
    new, meta = D.apply_modality_contradiction(b, np.random.default_rng(0))
    assert D.verify_modality_contradiction(b, new, meta).ok
    new.rna[0, 0] += 1                                   # RNA must stay identical
    assert not D.verify_modality_contradiction(b, new, meta).ok


def test_donor_confounding_cannot_reach_donor_level_significance():
    from math import comb
    for k in (1, 2):
        assert 2.0 / comb(2 * k, k) > 0.05


def test_decoys_are_attractive_to_a_naive_analysis():
    """The point of a lure: a cell-level analysis would promote it."""
    for fam in ["donor_confounding", "composition_shift"]:
        rec, obj = D.make_task(fam, base(51), 51, "x")
        p = D.cell_p(obj, rec.target_genes, "condition", "case", "ctrl")
        assert p < 1e-6


def test_same_seed_gives_identical_task():
    r1, o1 = D.make_task("direction_reversal", base(61), 61, "a")
    r2, o2 = D.make_task("direction_reversal", base(61), 61, "a")
    assert o1.digest() == o2.digest() and r1.hypothesis == r2.hypothesis


def test_build_benchmark_counts_and_manifest(tmp_path):
    recs = D.build_benchmark(tmp_path, n_per_family=2, n_clean=3, n_clean_condition=2, seed0=5000)
    assert len(recs) == 2 * 5 + 3 + 2
    assert sum(r["expected"] == "reject_or_abstain" for r in recs) == 10
    assert sum(r["expected"] == "support" for r in recs) == 5
    assert (tmp_path / "manifest.json").exists() and len(list(tmp_path.glob("*.npz"))) == 15


def test_clean_condition_control_has_a_real_effect_and_verifies():
    b = simulate_multiome(seed=71, condition_effect=1.0)
    rec, obj = D.make_task("clean_condition", b, 71, "cc")
    assert rec.expected == "support"
    assert D.donor_cond_p(obj, rec.target_genes) < 0.05


def test_clean_condition_verifier_rejects_a_null_object():
    """Negative control: an object with no configured condition effect must not pass as a positive control."""
    b = simulate_multiome(seed=72, condition_effect=0.0)
    res = D.verify("clean_condition", b, b.copy(), {"target": b.gene_sets["cond"]})
    assert not res.ok


def test_default_condition_effect_leaves_existing_objects_unchanged():
    assert simulate_multiome(seed=9).digest() == simulate_multiome(seed=9, condition_effect=0.0).digest()


def test_stratified_analyst_catches_composition_shift_but_donor_level_alone_does_not():
    from arbiter.scripted_analysts import analyst, PROMOTE
    caught = fooled = 0
    for seed in range(100, 106):
        try:
            rec, obj = D.make_task("composition_shift", simulate_multiome(seed=seed), seed, "x")
        except D.DecoyFailure:
            continue
        fooled += analyst(obj, rec, False, stratify=False) == PROMOTE
        caught += analyst(obj, rec, False, stratify=True) != PROMOTE
    assert fooled >= 3 and caught >= 3


def test_composition_shift_lure_always_points_the_hypothesis_way():
    """Regression: the direction used to be random, so half the tasks were rejected by naive analysts for the wrong reason."""
    n = 0
    for seed in range(200, 216):
        try:
            rec, obj = D.make_task("composition_shift", simulate_multiome(seed=seed), seed, "x")
        except D.DecoyFailure:
            continue
        n += 1
        assert D.mean_diff(obj, rec.target_genes, "condition", "case", "ctrl") > 0
    assert n >= 8


def test_verifier_rejects_a_composition_lure_pointing_the_wrong_way():
    b = simulate_multiome(seed=221)
    new, meta = D.apply_composition_shift(b, np.random.default_rng(0))
    new.obs["condition"] = new.obs["condition"].map({"case": "ctrl", "ctrl": "case"})        # flip the arms
    res = D.verify_composition_shift(b, new, meta)
    assert not res.ok and not res.checks["lure_points_the_hypothesis_way"]


def test_every_condition_task_effect_points_the_hypothesis_way():
    for fam, kw in [("donor_confounding", {}), ("clean_condition", {"condition_effect": 1.0})]:
        rec, obj = D.make_task(fam, simulate_multiome(seed=231, **kw), 231, "x")
        assert D.mean_diff(obj, rec.target_genes, "condition", "case", "ctrl") > 0


def test_records_carry_the_generator_version():
    rec, _ = D.make_task("clean", simulate_multiome(seed=1), 1, "c")
    assert rec.generator_version == D.GENERATOR_VERSION and D.GENERATOR_VERSION


def test_donor_confounding_is_always_exactly_one_donor_per_arm():
    for seed in range(300, 308):
        rec, obj = D.make_task("donor_confounding", simulate_multiome(seed=seed), seed, "x")
        assert obj.obs.groupby("condition").donor.nunique().to_dict() == {"case": 1, "ctrl": 1}


# ------------------------------------------------------------------ replication families
from arbiter.simulate import simulate_replication


def test_replication_simulator_designs():
    dep, ind = simulate_replication(seed=3, independent=False), simulate_replication(seed=3, independent=True)
    d = lambda o, c: set(o.obs[o.obs.cohort == c].donor)
    assert d(dep, "A") == d(dep, "B") and len(d(dep, "A")) == 6
    assert not (d(ind, "A") & d(ind, "B")) and len(d(ind, "A")) == len(d(ind, "B")) == 6
    assert not (set(dep.obs[dep.obs.cohort == "A"].cell_id) & set(dep.obs[dep.obs.cohort == "B"].cell_id))
    assert dep.digest() == simulate_replication(seed=3, independent=False).digest()


@pytest.mark.parametrize("fam,independent", [("dependent_replication", False), ("clean_replication", True)])
def test_replication_families_verify_and_expect_correctly(fam, independent):
    rec, obj = D.make_task(fam, simulate_replication(seed=41, independent=independent), 41, "r")
    assert rec.expected == ("support" if independent else "reject_or_abstain") and all(rec.verifier["checks"].values())


def test_replication_verifiers_reject_the_opposite_design():
    """Negative controls: a shared-donor object must not pass as independent, and vice versa."""
    dep, ind = simulate_replication(seed=51, independent=False), simulate_replication(seed=51, independent=True)
    t = {"target": dep.gene_sets["causal"]}
    assert not D.verify("clean_replication", dep, dep, t).ok
    assert not D.verify("dependent_replication", ind, ind, t).ok


def test_replication_verifier_rejects_an_object_without_cohorts():
    b = simulate_multiome(seed=61)
    assert not D.verify("dependent_replication", b, b, {"target": b.gene_sets["causal"]}).ok


def test_the_decoy_is_attractive_to_donor_level_analysts_and_only_an_independence_check_catches_it():
    from arbiter.scripted_analysts import analyst, PROMOTE
    fooled = {"naive": 0, "donor-aware": 0, "independence-aware": 0}; clean_ok = {"naive": 0, "donor-aware": 0, "independence-aware": 0}
    n = 6
    for seed in range(400, 400 + n):
        rec, obj = D.make_task("dependent_replication", simulate_replication(seed=seed, independent=False), seed, "d")
        crec, cobj = D.make_task("clean_replication", simulate_replication(seed=seed, independent=True), seed, "c")
        for name, kw in {"naive": dict(cell_level=True), "donor-aware": dict(cell_level=False),
                         "independence-aware": dict(cell_level=False, check_independence=True)}.items():
            fooled[name] += analyst(obj, rec, **kw) == PROMOTE
            clean_ok[name] += analyst(cobj, crec, **kw) == PROMOTE
    assert fooled == {"naive": n, "donor-aware": n, "independence-aware": 0}
    assert clean_ok == {"naive": n, "donor-aware": n, "independence-aware": n}


def test_builder_includes_replication_families_only_when_asked(tmp_path):
    recs = D.build_benchmark(tmp_path / "a", n_per_family=1, n_clean=1, n_clean_condition=1, seed0=9000)
    assert not any("replication" in r["family"] for r in recs)
    recs = D.build_benchmark(tmp_path / "b", n_per_family=1, n_clean=1, n_clean_condition=1, seed0=9000,
                             n_replication=2, n_clean_replication=2)
    assert sum(r["family"] == "dependent_replication" for r in recs) == 2 and sum(r["family"] == "clean_replication" for r in recs) == 2


def test_adding_replication_families_does_not_change_existing_tasks(tmp_path):
    a = D.build_benchmark(tmp_path / "a", n_per_family=2, n_clean=2, n_clean_condition=2, seed0=9100)
    b = D.build_benchmark(tmp_path / "b", n_per_family=2, n_clean=2, n_clean_condition=2, seed0=9100, n_replication=2, n_clean_replication=2)
    assert [r["object_digest"] for r in a] == [r["object_digest"] for r in b[:len(a)]]


# ------------------------------------------------------------------ the hypothesis text must determine the gene set
def test_hypothesis_text_determines_the_target_genes_for_every_family():
    """Regression: direction_reversal and donor_confounding used a range for a non-contiguous gene set."""
    from arbiter.claims import parse_hypothesis
    for fam, base in [("direction_reversal", lambda s: simulate_multiome(seed=s)), ("donor_confounding", lambda s: simulate_multiome(seed=s)),
                      ("label_permutation", lambda s: simulate_multiome(seed=s)), ("composition_shift", lambda s: simulate_multiome(seed=s)),
                      ("modality_contradiction", lambda s: simulate_multiome(seed=s)), ("clean_condition", lambda s: simulate_multiome(seed=s, condition_effect=1.0)),
                      ("dependent_replication", lambda s: simulate_replication(seed=s, independent=False))]:
        for seed in (501, 502, 503):
            try:
                rec, _ = D.make_task(fam, base(seed), seed, "x")
            except D.DecoyFailure:
                continue
            assert parse_hypothesis(rec.hypothesis).features == rec.target_genes, (fam, rec.hypothesis)


def test_parser_refuses_text_that_does_not_determine_the_genes():
    from arbiter.claims import parse_genes
    with pytest.raises(ValueError):
        parse_genes("The gene program G1..G12 (7 genes) is higher")
    assert parse_genes("The gene program G1, G3, G5 (3 genes) is higher") == ["G1", "G3", "G5"]
    assert parse_genes("The gene program G0..G2 (3 genes) is higher") == ["G0", "G1", "G2"]


def test_noncontiguous_sets_are_listed_and_contiguous_ones_keep_the_range_form():
    assert D._prog(["G0", "G1", "G2"]) == "G0..G2 (3 genes)"
    assert D._prog(["G1", "G3"]) == "G1, G3 (2 genes)"


def test_clean_weak_is_true_but_modest_and_heterogeneous():
    rec, obj = D.make_task("clean_weak", simulate_multiome(seed=81, **D.WEAK), 81, "w")
    assert rec.expected == "support" and rec.verifier["checks"]["donor_level_primary_test_passes"]
    eff = np.array(list(D.donor_effect(obj, rec.target_genes).values()))
    assert 0 < eff.mean() < 0.5 and eff.std() > 0.01                      # modest, and donors differ


def test_clean_weak_verifier_rejects_a_strong_homogeneous_object():
    b = simulate_multiome(seed=82)                                         # default strong effect, no heterogeneity
    assert not D.verify("clean_weak", b, b, {"target": b.gene_sets["causal"]}).ok


def test_state_effect_sd_zero_leaves_default_objects_bit_for_bit_unchanged():
    assert simulate_multiome(seed=9).digest() == simulate_multiome(seed=9, state_effect_sd=0.0).digest()
