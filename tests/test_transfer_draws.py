import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("s64", HERE / "64_replication_transfer_all_draws.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _release(i, seed):
    return {"task_id": f"rd_clean_replication_{i:02d}", "family": "rd_clean_replication", "task_index": i, "attempt": 1,
            "build": {"cell_types": ["X", "Y"], "seed": seed, "cohort_a_donors": ["d1", "d2"], "cohort_b_donors": ["d3", "d4"]}}


def test_draws_reads_released_rows_from_build_and_rejected_rows_from_either_log_format(tmp_path):
    m = _load()
    (tmp_path / "task_manifest.json").write_text(json.dumps([_release(1, 5001), _release(2, 6001),
                                                             {"task_id": "other", "family": "rd_clean", "build": {}}]))
    (tmp_path / "rejected_draws.json").write_text(json.dumps([
        {"family": "rd_clean_replication", "task": 2, "attempt": 3, "failures": ["x"], "seed": 6003, "pair": ["P", "Q"]},
        {"family": "rd_clean_replication", "task": 1, "attempt": 2, "failures": ["x"]},
        {"family": "rd_clean_replication", "task": 1, "attempt": 4, "failures": ["pair_not_state_eligible"]},
        {"family": "rd_clean_replication", "task": 1, "attempt": 5, "error": "ValueError: x"},
        {"family": "rd_clean", "task": 1, "attempt": 1, "failures": ["x"]}]))
    items = m.draws(tmp_path)
    assert [i["status"] for i in items] == ["released", "released", "rejected", "rejected"]
    assert items[0]["seed"] == 5001 and items[0]["cohorts"] == ({"d1", "d2"}, {"d3", "d4"})
    assert (items[2]["seed"], items[2]["pair"]) == (6003, ["P", "Q"])
    assert (items[3]["seed"], items[3]["pair"]) == (5002, ["X", "Y"])
