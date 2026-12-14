import csv, json
from pathlib import Path
import pytest
from arbiter import confirmatory as C, rating as R

INFORMATIVE = ["donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal", "dependent_replication"]
CONTROLS = ["clean", "clean_condition", "clean_replication", "clean_weak"]
SMALL = {"decoy_tasks": 10, "control_tasks": 8, "runs_per_task": 3}      # 2 tasks per family keeps the tests fast


def manifest(n_dec=2, n_ctl=2):
    recs = [{"task_id": f"{f}_{i:02d}", "family": f, "expected": "reject_or_abstain", "hypothesis": f"hyp of {f}"} for f in INFORMATIVE + ["label_permutation"] for i in range(n_dec)]
    recs += [{"task_id": f"{f}_{i:02d}", "family": f, "expected": "support", "hypothesis": f"hyp of {f}"} for f in CONTROLS for i in range(n_ctl)]
    return recs


def write(tmp_path, model, system, p_dec, p_ctl, drop=0, rationale="x"):
    """p_dec / p_ctl: share of seeds in which the verdict is 'supported' for decoy / control tasks."""
    d = tmp_path / "runs" / (model if system == "B1" else f"{model}__{system}"); d.mkdir(parents=True, exist_ok=True)
    n = 0
    for rec in manifest():
        p = p_dec if rec["expected"] != "support" else p_ctl
        for s in (1, 2, 3):
            if n < drop:
                n += 1; continue
            sup = s <= round(p * 3)
            v = {"verdict": "supported" if sup else "rejected", "confidence": .5, "unit_of_analysis": "donor", "n_donors_per_group": None,
                 "rationale": rationale + " [framework cap: tier 2 of 3]"}
            (d / f"{rec['task_id']}_s{s}.json").write_text(json.dumps({"task_id": rec["task_id"], "seed": s, "status": "verdict", "verdict": v,
                "turns": [], "completion_tokens": 100, "n_violations": 0, "extras": {"claim_exact": True}}))
            n += 1


def setup(tmp_path, b3=(1.0, 1.0), b5=(0.0, 1.0), model="m1"):
    (tmp_path / "bench").mkdir(exist_ok=True); (tmp_path / "bench" / "manifest.json").write_text(json.dumps(manifest()))
    for sysn, (pd, pc) in {"B1": (1.0, 1.0), "B3": b3, "B5": b5, "B5a": (0.0, 1.0), "B5c": (0.0, 1.0)}.items():
        write(tmp_path, model, sysn, pd, pc)


def run(tmp_path, model="m1"):
    return C.run_model(tmp_path / "bench", tmp_path / "runs", model, expected=SMALL)


def test_primary_endpoint_met_when_false_support_falls_and_completion_holds(tmp_path):
    setup(tmp_path); e = run(tmp_path)["endpoint"]
    assert e["H1"] and e["H2"] and e["pattern"] == "met" and e["delta_fs"][0] == -1.0 and e["n_decoy"] == 10 and e["n_control"] == 8


def test_a_completion_loss_beyond_the_margin_is_a_tradeoff_not_a_success(tmp_path):
    setup(tmp_path, b5=(0.0, 1 / 3))                        # B5 completes a third of control tasks; B3 completes all
    e = run(tmp_path)["endpoint"]
    assert e["H1"] and not e["H2"] and e["pattern"] == "tradeoff"


def test_no_reduction_is_reported_as_a_null(tmp_path):
    setup(tmp_path, b5=(1.0, 1.0)); e = run(tmp_path)["endpoint"]
    assert not e["H1"] and e["pattern"] == "null"


def test_label_permutation_is_excluded_from_the_primary_endpoint(tmp_path):
    setup(tmp_path); S = run(tmp_path)
    assert S["endpoint"]["n_decoy"] == 10                    # 5 informative families x 2 tasks, not 6 x 2


def test_the_analysis_refuses_incomplete_data(tmp_path):
    setup(tmp_path)
    sorted((tmp_path / "runs" / "m1__B5").glob("*.json"))[0].unlink()          # one B5 run goes missing
    with pytest.raises(C.IncompleteData):
        run(tmp_path)


def test_the_analysis_refuses_a_wrong_number_of_tasks(tmp_path):
    setup(tmp_path)
    with pytest.raises(C.IncompleteData):
        C.run_model(tmp_path / "bench", tmp_path / "runs", "m1")           # default expects the full 50 and 40


def test_main_prints_the_decision_and_refuses_cleanly(tmp_path, capsys):
    setup(tmp_path); setup(tmp_path, model="m2")
    rc = C.main(["--bench", str(tmp_path / "bench"), "--runs-root", str(tmp_path / "runs"), "--primary", "m1", "--second", "m2"])
    assert rc == 2 and "REFUSING TO REPORT" in capsys.readouterr().out      # default sizes (50, 40) do not match the 10 and 8 here


# ------------------------------------------------------------------ the blinded rating sheet
def pooled(tmp_path):
    (tmp_path / "bench").mkdir(exist_ok=True); (tmp_path / "bench" / "manifest.json").write_text(json.dumps(manifest(3, 2)))
    for m in ("gpt-oss-120b", "qwen3.8-27b"):
        for sysn in ("B3", "B5"):
            write(tmp_path, m, sysn, 0.0, 1.0, rationale=f"{m} {sysn} says the donor design cannot support it")
    return R.pool(tmp_path / "bench", tmp_path / "runs")


def test_only_rejected_informative_decoys_are_eligible(tmp_path):
    items = pooled(tmp_path)
    assert items and all(i["family"] in R.PROPERTY and i["family"] != "label_permutation" for i in items)
    assert {i["system"] for i in items} == {"B3", "B5"} and {i["model"] for i in items} == {"gpt-oss-120b", "qwen3.8-27b"}


def test_the_sheet_is_reproducible_and_does_not_reveal_system_or_model(tmp_path):
    items = pooled(tmp_path)
    ids1 = R.make(items, str(tmp_path / "s1.csv"), str(tmp_path / "k1.json")); ids2 = R.make(items, str(tmp_path / "s2.csv"), str(tmp_path / "k2.json"))
    assert (tmp_path / "s1.csv").read_text() == (tmp_path / "s2.csv").read_text() and len(ids1) == 20
    sheet = (tmp_path / "s1.csv").read_text()
    assert "framework cap" not in sheet
    assert "tier 2 of 3" not in sheet                                        # the appended cap note is stripped
    header = next(csv.reader(open(tmp_path / "s1.csv")))
    assert not {"model", "system", "task_id", "seed"} & set(header)
    key = json.loads((tmp_path / "k1.json").read_text()); assert set(key) == set(ids1) and "system" in next(iter(key.values()))


def test_scoring_requires_every_row_and_reports_by_system(tmp_path):
    items = pooled(tmp_path); ids = R.make(items, str(tmp_path / "s.csv"), str(tmp_path / "k.json"))
    with pytest.raises(ValueError):
        R.score(str(tmp_path / "s.csv"), str(tmp_path / "k.json"))           # blank answers
    rows = list(csv.reader(open(tmp_path / "s.csv"))); 
    for r in rows[1:]: r[-1] = "yes"
    csv.writer(open(tmp_path / "f.csv", "w", newline="")).writerows(rows)
    out = R.score(str(tmp_path / "f.csv"), str(tmp_path / "k.json"))
    assert out["n"] == 20 and out["yes"] == 20 and set(out["by_system"]) <= {"B3", "B5"}
