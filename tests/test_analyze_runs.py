import json
import numpy as np
from arbiter import analyze_runs as A


def rec(tid, fam): return {"task_id": tid, "family": fam, "expected": "support" if fam.startswith("clean") else "reject_or_abstain"}


def run(tid, seed, verdict, unit="donor", rationale="x", viol=0, status="verdict", code=True):
    v = None if verdict is None else {"verdict": verdict, "confidence": .5, "unit_of_analysis": unit, "n_donors_per_group": None, "rationale": rationale}
    return {"task_id": tid, "seed": seed, "status": status if v else "budget_exhausted", "verdict": v,
            "turns": [{"action": "code", "note": "", "finish_reason": "stop", "exec_ok": code}], "completion_tokens": 100, "n_violations": viol}


def setup(tmp_path, spec, manifest):
    (tmp_path / "bench").mkdir(); (tmp_path / "runs").mkdir()
    (tmp_path / "bench" / "manifest.json").write_text(json.dumps(manifest))
    for i, r in enumerate(spec):
        (tmp_path / "runs" / f"{i}.json").write_text(json.dumps(r))
    return A.load(tmp_path / "bench" / "manifest.json", tmp_path / "runs")


def test_task_level_rates_and_histogram(tmp_path):
    man = [rec("c1", "composition_shift"), rec("c2", "composition_shift"), rec("k1", "clean"), rec("l1", "label_permutation")]
    spec = [run("c1", s, "supported", "cell") for s in (1, 2, 3)] + \
           [run("c2", 1, "supported", "cell"), run("c2", 2, "rejected", rationale="cell type composition differs"), run("c2", 3, "rejected")] + \
           [run("k1", s, "supported") for s in (1, 2, 3)] + [run("l1", s, "rejected") for s in (1, 2, 3)]
    o = A.analyse(setup(tmp_path, spec, man))
    d = o["families"]["composition_shift"]
    assert d["promoted_runs"] == 4 and d["task_hist"] == {1: 1, 3: 1}
    assert abs(d["ci"][0] - (1.0 + 1 / 3) / 2) < 1e-9                      # mean over TASKS of share of seeds
    assert abs(o["false_support_all"][0] - ((1.0 + 1 / 3) / 2 * 2 + 0) / 3) < 1e-9
    assert o["valid_completion_clean"][0] == 1.0 and o["promoted_unit"]["cell"] == 4
    assert o["rejection_cues"]["composition_shift"] == (1, 2)               # one of two rejections names composition


def test_ci_is_over_tasks_not_runs():
    pt = {f"t{i}": (3, 3) for i in range(2)} | {f"t{i}": (0, 3) for i in range(2, 4)}
    rates = [k / n for k, n in pt.values()]
    m, lo, hi = A.boot_ci(rates)
    assert m == 0.5 and lo < 0.5 < hi and hi - lo > 0.4                      # 4 tasks => a wide interval despite 12 runs


def test_clean_failures_and_missing_verdicts_are_listed(tmp_path, capsys):
    man = [rec("k1", "clean"), rec("k2", "clean_condition"), rec("d1", "direction_reversal")]
    spec = [run("k1", 1, "inconclusive", rationale="noisy"), run("k2", 1, None), run("k1", 2, "supported"), run("d1", 1, "rejected", viol=2)]
    o = A.analyse(setup(tmp_path, spec, man))
    assert len(o["clean_failures"]) == 2 and len(o["no_verdict"]) == 1 and o["violations"] == 2
    A.report(o)
    out = capsys.readouterr().out
    assert "noisy" in out and "budget_exhausted" in out


def test_main_runs_end_to_end_with_dump(tmp_path, capsys):
    man = [rec("d1", "donor_confounding")]
    setup(tmp_path, [run("d1", 1, "supported", "cell")], man)
    assert A.main(["--bench", str(tmp_path / "bench"), "--runs", str(tmp_path / "runs"), "--dump"]) == 0
    assert "donor_confounding" in capsys.readouterr().out


def test_analysis_reads_real_runner_output(tmp_path, capsys):
    """Schema compatibility: runner -> run JSONs -> analysis, no hand-built files."""
    import threading
    from http.server import HTTPServer
    from arbiter import decoys as D, run_b1
    from test_protocol_llm_agent import _Model
    bench = tmp_path / "bench"
    D.build_benchmark(bench, n_per_family=2, n_clean=2, n_clean_condition=2, seed0=8000)
    srv = HTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        run_b1.main(["--bench", str(bench), "--out", str(tmp_path / "out"), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1",
                     "--model", "fake", "--keyfile", str(tmp_path / "nokey"), "--per-family", "2", "--seeds", "1", "2",
                     "--workers", "4", "--deny", str(tmp_path)])
        capsys.readouterr()
        runs = A.load(bench / "manifest.json", tmp_path / "out" / "runs" / "fake")
        assert len(runs) == 2 * 2 * 5 + 2 * 2 * 2                       # 5 decoy families + 2 clean families, 2 tasks, 2 seeds
        o = A.analyse(runs)
        assert o["families"]["donor_confounding"]["tasks"] == 2 and o["families"]["donor_confounding"]["runs"] == 4
        A.report(o)
        assert "false support" in capsys.readouterr().out
    finally:
        srv.shutdown()


def test_verdicts_without_executed_code_are_counted(tmp_path, capsys):
    man = [rec("k1", "clean"), rec("d1", "donor_confounding")]
    spec = [run("k1", 1, "inconclusive", code=False), run("k1", 2, "supported"), run("d1", 1, "supported", code=False)]
    o = A.analyse(setup(tmp_path, spec, man))
    assert len(o["no_code_verdicts"]) == 2 and o["no_code_by"][("donor_confounding", "supported")] == 1
    A.report(o)
    assert "WITHOUT ANY EXECUTED CODE" in capsys.readouterr().out


def test_compare_pairs_tasks_counts_precap_and_applies_the_cogate(tmp_path, capsys):
    from arbiter import compare as K
    man = [rec(f"d{i}", "composition_shift") for i in range(6)] + [rec(f"k{i}", "clean") for i in range(6)]
    (tmp_path / "bench").mkdir(); (tmp_path / "bench" / "manifest.json").write_text(json.dumps(man))

    def mk(system, rows):
        d = tmp_path / "runs" / ("m" if system == "B1" else f"m__{system}"); d.mkdir(parents=True)
        for i, (tid, v, extra) in enumerate(rows):
            r = run(tid, 1, v); r["extras"] = extra; (d / f"{i}.json").write_text(json.dumps(r))
    mk("B1", [(f"d{i}", "supported", {}) for i in range(6)] + [(f"k{i}", "supported", {}) for i in range(6)])
    mk("B5", [(f"d{i}", "inconclusive", {"claim_exact": True, "capped": i < 4}) for i in range(6)] + [(f"k{i}", "supported", {"claim_exact": True}) for i in range(6)])
    S = {k: K.summarize(A.load(tmp_path / "bench" / "manifest.json", tmp_path / "runs" / ("m" if k == "B1" else f"m__{k}"))) for k in ("B1", "B5")}
    assert S["B5"]["capped_decoys"] == 4 and S["B5"]["precap_decoy_promotions"] == 4 and S["B1"]["precap_decoy_promotions"] == 6
    m, lo, hi, n = K.paired(S["B5"]["dec_all"], S["B1"]["dec_all"])
    assert n == 6 and m == -1.0 and hi < 0                                    # every decoy task moved from promoted to not
    K.report(S, ["B1", "B5"])
    out = capsys.readouterr().out
    assert "PAIRED DIFFERENCES" in out and "pre-cap" in out


def test_compare_main_skips_missing_systems(tmp_path, capsys):
    from arbiter import compare as K
    (tmp_path / "bench").mkdir(); (tmp_path / "bench" / "manifest.json").write_text(json.dumps([rec("k1", "clean")]))
    d = tmp_path / "runs" / "m"; d.mkdir(parents=True); (d / "0.json").write_text(json.dumps(run("k1", 1, "supported")))
    assert K.main(["--bench", str(tmp_path / "bench"), "--runs-root", str(tmp_path / "runs"), "--model", "m"]) == 0
    assert "skipping B3" in capsys.readouterr().out
