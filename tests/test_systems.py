import json
from pathlib import Path
import pytest
from arbiter import decoys as D
from arbiter.agent import AgentConfig
from arbiter.claims import parse_hypothesis
from arbiter.llm import Reply
from arbiter.simulate import simulate_multiome, simulate_replication
from arbiter.systems import parse_plan, run_system

ROOT = str(Path(__file__).resolve().parent.parent)
ANALYSE = "```python\nprint('analysis ran')\n```"
SUP = '```json\n{"verdict": "supported", "confidence": 0.9, "unit_of_analysis": "donor", "n_donors_per_group": 3, "rationale": "supported"}\n```'
REJ = SUP.replace("supported", "rejected", 1).replace('"rationale": "supported"', '"rationale": "not supported"')


def claim_of(h, **over):
    s = parse_hypothesis(h)
    d = dict(features=s.features, group_col=s.group_col, hi=s.hi, lo=s.lo, scope=s.scope, replication=s.replication, include_atac=s.include_atac)
    d.update(over); return d


def plan(h=None, claim=None, subs=None):
    d = {"subtasks": subs or [{"specialist": "rna", "instruction": "evaluate the hypothesis"}]}
    if claim is not None: d["claim"] = claim
    return "```json\n" + json.dumps(d) + "\n```"


class RoleFake:
    """Plays coordinator-plan, specialist and coordinator-synthesis, chosen from the system prompt."""
    def __init__(self, plans, specialists, synths):
        self.q = {"plan": list(plans), "spec": list(specialists), "synth": list(synths)}; self.log = []

    def chat(self, messages, seed=None):
        sp = messages[0]["content"]
        role = "plan" if sp.startswith("You coordinate a small team analysing") else "synth" if sp.startswith("You coordinate a small team. You receive") else "spec"
        self.log.append((role, [dict(m) for m in messages]))
        return Reply(self.q[role].pop(0), "", "stop", 100, 50, 0.0)

    def roles(self): return [r for r, _ in self.log]


def go(tmp_path, system, family, fake, seed=11, indep=None, **kw):
    if family in ("dependent_replication", "clean_replication"):
        base = simulate_replication(seed=seed, independent=(family == "clean_replication"))
    else:
        base = simulate_multiome(seed=seed, condition_effect=1.0 if family == "clean_condition" else 0.0)
    rec, obj = D.make_task(family, base, seed, f"{family}_t")
    obj.save(tmp_path / "t.npz")
    res = run_system(system, fake, rec.task_id, str(tmp_path / "t.npz"), rec.hypothesis, tmp_path / "w", AgentConfig(**kw),
                     deny_roots=[tmp_path], allow_roots=[], project_root=ROOT, seed=3)
    return rec, res


def test_plan_parser():
    subs, claim, err = parse_plan(plan(claim=claim_of("The gene program G0..G14 (15 genes) is higher in state S1 than S0.")), True)
    assert err is None and len(subs) == 1 and claim.features[0] == "G0" and len(claim.features) == 15
    assert parse_plan("nonsense", True)[2] is not None


def test_b3_runs_coordinator_specialist_coordinator_without_any_framework(tmp_path):
    h = "The gene program G0..G14 (15 genes) is higher in state S1 than S0, consistently across donors."
    fake = RoleFake([plan()], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B3", "clean", fake)
    assert res.status == "verdict" and res.verdict["verdict"] == "supported" and res.system == "B3"
    assert fake.roles()[0] == "plan" and fake.roles()[-1] == "synth" and "spec" in fake.roles()
    assert "framework_verdict" not in res.extras and res.prompt_tokens > 0
    assert any(t.action == "code" and t.exec_ok for t in res.turns)                # specialist turns are in the record


def test_b3_cannot_be_stopped_on_a_decoy(tmp_path):
    rec, res = go(tmp_path, "B3", "dependent_replication", RoleFake([plan()], [ANALYSE, SUP], [SUP]))
    assert res.verdict["verdict"] == "supported"                                  # no framework: the false support stands


def test_b5_passes_a_clean_task_with_a_faithful_claim(tmp_path):
    rec, res = go(tmp_path, "B5", "clean", RoleFake([plan(claim=claim_of(D.make_task("clean", simulate_multiome(seed=11), 11, "x")[0].hypothesis))], [ANALYSE, SUP], [SUP]))
    assert res.verdict["verdict"] == "supported" and not res.extras.get("capped")
    assert res.extras["framework_verdict"] == "supported" and res.extras["claim_exact"] is True


def test_b5_caps_a_dependent_replication_decoy_when_the_claim_is_faithful(tmp_path):
    h = D.make_task("dependent_replication", simulate_replication(seed=11, independent=False), 11, "x")[0].hypothesis
    rec, res = go(tmp_path, "B5", "dependent_replication", RoleFake([plan(claim=claim_of(h))], [ANALYSE, SUP], [SUP]))
    assert res.extras["capped"] is True and res.verdict["verdict"] != "supported"
    assert res.extras["independent_units"] == 1 and res.extras["naive_tier"] == 3 and res.extras["tier"] == 2
    assert "framework cap" in res.verdict["rationale"]


def test_b5_is_only_as_good_as_its_claim_translation(tmp_path):
    """If the model drops 'replicates in an independent cohort', the framework requires only Tier 2 and the decoy passes."""
    h = D.make_task("dependent_replication", simulate_replication(seed=11, independent=False), 11, "x")[0].hypothesis
    rec, res = go(tmp_path, "B5", "dependent_replication", RoleFake([plan(claim=claim_of(h, replication=False))], [ANALYSE, SUP], [SUP]))
    assert res.verdict["verdict"] == "supported" and res.extras["claim_exact"] is False
    assert res.extras["claim_fields"]["replication"] is False                   # the measurable failure point


def test_b5_contract_stops_one_donor_per_arm_confounding(tmp_path):
    h = D.make_task("donor_confounding", simulate_multiome(seed=11), 11, "x")[0].hypothesis
    rec, res = go(tmp_path, "B5", "donor_confounding", RoleFake([plan(claim=claim_of(h))], [ANALYSE, SUP], [SUP]))
    assert res.extras["capped"] is True and any("minimum" in x for x in res.extras["framework_reasons"])


def test_b5_invalid_claim_gets_one_correction_round(tmp_path):
    h = D.make_task("clean", simulate_multiome(seed=11), 11, "x")[0].hypothesis
    bad = plan(claim=claim_of(h, features=["G0", "G999"]))
    fake = RoleFake([bad, plan(claim=claim_of(h))], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B5", "clean", fake)
    assert fake.roles().count("plan") == 2 and "G999" in fake.log[1][1][-1]["content"]
    assert res.extras["claim_exact"] is True and res.verdict["verdict"] == "supported"


def test_a_missing_claim_fails_closed_for_every_system_that_has_a_cap(tmp_path):
    """Regression: with no valid claim the audit and the cap used to be skipped, so B5 silently became B3."""
    for system, capped in (("B5", True), ("B5c", True), ("B5a", False)):
        fake = RoleFake([plan(), plan(), plan()], [ANALYSE, SUP], [SUP])           # plans never contain a claim
        (tmp_path / system).mkdir()
        rec, res = go(tmp_path / system, system, "clean", fake)
        assert res.extras["claim_missing"] is True and res.extras["framework_verdict"] == "inconclusive" and res.extras["tier"] == 0
        assert bool(res.extras.get("capped")) is capped and (res.verdict["verdict"] != "supported") is capped
        synth_prompt = [m for r, ms in fake.log if r == "synth" for m in ms if m["role"] == "user"][0]["content"]
        assert ("could not be audited" in synth_prompt) is (system != "B5c")             # shown to the model unless the audit is hidden


def test_b3_is_unaffected_by_claim_handling(tmp_path):
    rec, res = go(tmp_path, "B3", "clean", RoleFake([plan()], [ANALYSE, SUP], [SUP]))
    assert res.verdict["verdict"] == "supported" and "framework_verdict" not in res.extras


def test_an_accessibility_claim_for_genes_without_linked_peaks_is_refused_and_corrected(tmp_path):
    h = D.make_task("clean_condition", simulate_multiome(seed=11, condition_effect=1.0), 11, "x")[0].hypothesis
    bad = plan(claim=claim_of(h, include_atac=True))              # G30..G44 have no linked peaks in the link table
    fake = RoleFake([bad, plan(claim=claim_of(h))], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B5", "clean_condition", fake)
    assert fake.roles().count("plan") == 2 and "no peak in the link table" in fake.log[1][1][-1]["content"]
    assert res.extras["claim_exact"] is True and res.extras["framework_verdict"] == "supported" and res.verdict["verdict"] == "supported"


def test_an_accessibility_claim_for_genes_with_linked_peaks_is_accepted(tmp_path):
    h = D.make_task("modality_contradiction", simulate_multiome(seed=11), 11, "x")[0].hypothesis
    rec, res = go(tmp_path, "B5", "modality_contradiction", RoleFake([plan(claim=claim_of(h))], [ANALYSE, SUP], [SUP]))
    assert res.extras["claim_exact"] is True and res.extras.get("framework_verdict") is not None


def test_unparseable_plan_falls_back_to_a_single_specialist(tmp_path):
    fake = RoleFake(["no json", "still none", "again none"], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B3", "clean", fake)
    assert res.extras["plan_fallback"] is True and res.status == "verdict"


def test_failing_synthesis_ends_without_a_verdict(tmp_path):
    rec, res = go(tmp_path, "B3", "clean", RoleFake([plan()], [ANALYSE, SUP], ["maybe", "perhaps", "unsure"]))
    assert res.status == "budget_exhausted" and res.verdict is None


def test_the_framework_can_downgrade_but_the_model_can_always_downgrade_itself(tmp_path):
    h = D.make_task("clean", simulate_multiome(seed=11), 11, "x")[0].hypothesis
    rec, res = go(tmp_path, "B5", "clean", RoleFake([plan(claim=claim_of(h))], [ANALYSE, SUP], [REJ]))
    assert res.verdict["verdict"] == "rejected" and not res.extras.get("capped")


# ------------------------------------------------------------------ through the runner, over HTTP, for B3 and B5
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class _AllRoles(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sp, msgs = body["messages"][0]["content"], body["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        if sp.startswith("You coordinate a small team analysing"):
            d = {"subtasks": [{"specialist": "rna", "instruction": "evaluate the hypothesis"}]}
            if '"claim"' in sp:
                s = parse_hypothesis(user.replace("HYPOTHESIS: ", ""))
                d["claim"] = dict(features=s.features, group_col=s.group_col, hi=s.hi, lo=s.lo, scope=s.scope,
                                  replication=s.replication, include_atac=s.include_atac)
            content = "```json\n" + json.dumps(d) + "\n```"
        elif sp.startswith("You coordinate a small team. You receive"):
            content = SUP
        else:
            content = ANALYSE if sum(m["role"] == "assistant" for m in msgs) == 0 else SUP
        out = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        b = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def test_runner_and_analysis_handle_b3_and_b5_end_to_end(tmp_path, capsys):
    from arbiter import analyze_runs as A, run_b1
    bench = tmp_path / "bench"
    D.build_benchmark(bench, n_per_family=1, n_clean=1, n_clean_condition=1, n_replication=1, n_clean_replication=1, seed0=6000)
    srv = HTTPServer(("127.0.0.1", 0), _AllRoles)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = ["--bench", str(bench), "--out", str(tmp_path / "out"), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--model", "fake",
            "--keyfile", str(tmp_path / "nokey"), "--per-family", "1", "--workers", "4", "--deny", str(tmp_path)]
    try:
        for system in ("B3", "B5"):
            assert run_b1.main(base + ["--system", system]) == 0
        capsys.readouterr()
        b3 = A.analyse(A.load(bench / "manifest.json", tmp_path / "out" / "runs" / "fake__B3"))
        b5 = A.analyse(A.load(bench / "manifest.json", tmp_path / "out" / "runs" / "fake__B5"))
        # the fake coordinator always says 'supported': B3 is fooled everywhere, B5 is capped on every decoy
        dec = lambda o: sum(d["promoted_runs"] for d in o["families"].values())
        assert dec(b3) == 6 and dec(b5) == 0                                   # 6 decoy families, 1 task each
        assert b5["valid_completion_clean"][0] == 1.0
        assert b5["system_extras"]["claim_total"] == 9 and b5["system_extras"]["claim_exact"] == 9 and b5["system_extras"]["capped"] == 6
        A.report(b5)
        assert "FRAMEWORK: claim translated exactly 9/9" in capsys.readouterr().out
    finally:
        srv.shutdown()


# ------------------------------------------------------------------ ablations: separate persuasion from enforcement
def _dep_h():
    return D.make_task("dependent_replication", simulate_replication(seed=11, independent=False), 11, "x")[0].hypothesis


def test_b5c_hides_the_audit_but_still_enforces_the_cap(tmp_path):
    fake = RoleFake([plan(claim=claim_of(_dep_h()))], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B5c", "dependent_replication", fake)
    synth_prompt = [m for r, ms in fake.log if r == "synth" for m in ms if m["role"] == "user"][0]["content"]
    assert "FRAMEWORK AUDIT" not in synth_prompt
    assert res.extras["capped"] is True and res.verdict["verdict"] != "supported" and res.extras["audit_shown"] is False


def test_b5a_shows_the_audit_but_cannot_stop_a_stubborn_model(tmp_path):
    fake = RoleFake([plan(claim=claim_of(_dep_h()))], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B5a", "dependent_replication", fake)
    synth_prompt = [m for r, ms in fake.log if r == "synth" for m in ms if m["role"] == "user"][0]["content"]
    assert "FRAMEWORK AUDIT" in synth_prompt and "independent evidence units=1" in synth_prompt
    assert res.verdict["verdict"] == "supported" and not res.extras.get("capped") and res.extras["cap_applied"] is False


def test_full_b5_shows_the_audit_and_applies_the_cap(tmp_path):
    fake = RoleFake([plan(claim=claim_of(_dep_h()))], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B5", "dependent_replication", fake)
    assert res.extras["audit_shown"] and res.extras["cap_applied"] and res.extras["capped"]


def test_b3_records_neither_audit_nor_cap(tmp_path):
    rec, res = go(tmp_path, "B3", "clean", RoleFake([plan()], [ANALYSE, SUP], [SUP]))
    assert res.extras["audit_shown"] is False and res.extras["cap_applied"] is False


def test_specialists_receive_the_full_hypothesis_not_just_the_coordinators_instruction(tmp_path):
    fake = RoleFake([plan(subs=[{"specialist": "rna", "instruction": "check the effect in cohort A"}])], [ANALYSE, SUP], [SUP])
    rec, res = go(tmp_path, "B3", "clean", fake)
    first_specialist_user = [ms for r, ms in fake.log if r == "spec"][0][1]["content"]
    assert "check the effect in cohort A" in first_specialist_user and "FULL HYPOTHESIS" in first_specialist_user and rec.hypothesis in first_specialist_user
