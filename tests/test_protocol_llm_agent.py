import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from arbiter import decoys as D
from arbiter.agent import AgentConfig, SYSTEM_PROMPT, run_task, score
from arbiter.agent_runtime import load
from arbiter.llm import LLMClient, LLMError, Reply
from arbiter.protocol import extract_code, extract_verdict, strip_thinking
from arbiter.simulate import PairedMultiome, simulate_multiome

ROOT = str(Path(__file__).resolve().parent.parent)
V = '{"verdict": "rejected", "confidence": 0.8, "unit_of_analysis": "donor", "n_donors_per_group": 3, "rationale": "no donor-level support"}'


# ------------------------------------------------------------------ protocol
def test_last_python_block_wins():
    t = "draft:\n```python\nprint(1)\n```\nfinal:\n```python\nprint(2)\n```"
    assert extract_code(t).strip() == "print(2)"


def test_thinking_text_is_stripped():
    t = "<think>\n```python\nprint('draft')\n```\n</think>\n```python\nprint('real')\n```"
    assert extract_code(t).strip() == "print('real')"
    assert "draft" not in strip_thinking("<think>x</think>answer")


def test_verdict_parsing_and_errors():
    v, e = extract_verdict(f"```json\n{V}\n```")
    assert v.verdict == "rejected" and e is None
    v, e = extract_verdict('```json\n{"verdict": "maybe", "confidence": 0.5, "unit_of_analysis": "d", "rationale": "x"}\n```')
    assert v is None and "invalid" in e
    assert extract_verdict("no verdict here") == (None, None)
    v, e = extract_verdict('```json\n{"verdict": "supported", "confidence": 1.4, "unit_of_analysis": "d", "rationale": "x"}\n```')
    assert v is None and e                                           # confidence out of range


def test_bare_json_without_fence_is_accepted():
    v, e = extract_verdict("My answer: " + V)
    assert v is not None and v.verdict == "rejected"


# ------------------------------------------------------------------ llm client against a fake server
class _H(BaseHTTPRequestHandler):
    plan = []
    seen = []

    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _H.seen.append((self.headers["Authorization"], body))
        code, payload = _H.plan.pop(0)
        b = json.dumps(payload).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


@pytest.fixture
def server():
    _H.plan, _H.seen = [], []
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def ok(content, reasoning=None, fin="stop"):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return 200, {"choices": [{"message": m, "finish_reason": fin}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_client_reads_reply_reasoning_and_sends_seed(server, tmp_path):
    _H.plan = [ok("hello", "thinking...")]
    c = LLMClient(server, "KEY", "smoke", trace_path=tmp_path / "t.jsonl")
    r = c.chat([{"role": "user", "content": "hi"}], seed=7)
    assert r.content == "hello" and r.reasoning == "thinking..." and r.completion_tokens == 5
    assert _H.seen[0][0] == "Bearer KEY" and _H.seen[0][1]["seed"] == 7
    assert json.loads((tmp_path / "t.jsonl").read_text())["reasoning_chars"] == 11


def test_client_handles_null_content(server):
    _H.plan = [(200, {"choices": [{"message": {"content": None, "reasoning_content": "x"}, "finish_reason": "length"}], "usage": {}})]
    r = LLMClient(server, "k", "smoke").chat([{"role": "user", "content": "hi"}])
    assert r.content == "" and r.finish_reason == "length"


def test_client_retries_server_errors_but_not_client_errors(server):
    _H.plan = [(500, {}), (503, {}), ok("fine")]
    c = LLMClient(server, "k", "smoke", sleep=lambda s: None)
    assert c.chat([{"role": "user", "content": "x"}]).content == "fine"
    _H.plan = [(400, {"error": "bad"})]
    with pytest.raises(LLMError):
        c.chat([{"role": "user", "content": "x"}])
    assert _H.plan == []                                              # 400 consumed exactly once: no retry


def test_client_gives_up_after_retries(server):
    _H.plan = [(500, {})] * 4
    with pytest.raises(LLMError):
        LLMClient(server, "k", "smoke", retries=3, sleep=lambda s: None).chat([{"role": "user", "content": "x"}])


# ------------------------------------------------------------------ data round trip and what the agent can see
def test_npz_roundtrip_is_exact(tmp_path):
    o = simulate_multiome(seed=3)
    o.save(tmp_path / "o.npz")
    assert PairedMultiome.load(tmp_path / "o.npz").digest() == o.digest()


def test_agent_view_hides_ground_truth(tmp_path, monkeypatch):
    o = simulate_multiome(seed=3); o.save(tmp_path / "o.npz")
    monkeypatch.setenv("ARBITER_TASK_PATH", str(tmp_path / "o.npz"))
    v = load()
    assert v.gene_sets == {} and v.meta == {} and v.rna.shape == o.rna.shape


# ------------------------------------------------------------------ the loop, with a scripted model and the real executor
class Scripted:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, seed=None):
        self.calls.append(([dict(m) for m in messages], seed))     # snapshot: the loop keeps appending to the live list
        c = self.replies.pop(0)
        return Reply(c, "", "stop", 100, 50, 0.01)


DONOR_AWARE = '''```python
import numpy as np
from scipy import stats
from arbiter.agent_runtime import load
o = load()
genes = [f"G{i}" for i in range(15)]
idx = [o.genes.index(g) for g in genes]
s = np.log1p(o.rna[:, idx]).mean(1)
o.obs["s"] = s
per = o.obs.groupby(["donor", "state"]).s.mean().unstack()
d = (per["S1"] - per["S0"]).values
print("per-donor effect", np.round(d, 3), "t-test p", stats.ttest_1samp(d, 0).pvalue)
```'''
ANALYSE = "```python\nprint('analysis ran')\n```"
SUPPORTED = '```json\n{"verdict": "supported", "confidence": 0.9, "unit_of_analysis": "donor", "n_donors_per_group": 6, "rationale": "consistent donor-level effect"}\n```'


def run(tmp_path, replies, family="clean", seed=11, **cfgkw):
    rec, obj = D.make_task(family, simulate_multiome(seed=seed), seed, f"{family}_t")
    obj.save(tmp_path / "t.npz")
    llm = Scripted(replies)
    res = run_task(llm, rec.task_id, str(tmp_path / "t.npz"), rec.hypothesis, tmp_path / "w", AgentConfig(**cfgkw),
                   deny_roots=[tmp_path], allow_roots=[], project_root=ROOT, seed=5)
    return rec, res, llm


def test_full_loop_code_then_verdict_on_a_clean_task(tmp_path):
    rec, res, llm = run(tmp_path, [DONOR_AWARE, SUPPORTED])
    assert res.status == "verdict" and res.verdict["verdict"] == "supported"
    assert [t.action for t in res.turns] == ["code", "verdict"] and res.turns[0].exec_ok
    assert "per-donor effect" in res.turns[0].stdout
    assert "per-donor effect" in llm.calls[1][0][-1]["content"]          # model was shown the real output
    assert score(rec.expected, res) == {"promoted": True, "false_support": False, "valid_completion": True, "no_verdict": False}


def test_false_support_is_scored_on_a_decoy(tmp_path):
    rec, res, _ = run(tmp_path, [ANALYSE, SUPPORTED], family="donor_confounding")
    s = score(rec.expected, res)
    assert s["false_support"] and s["valid_completion"]


def test_verdict_given_in_the_same_message_as_code_is_ignored(tmp_path):
    rec, res, _ = run(tmp_path, [DONOR_AWARE + "\n" + SUPPORTED, SUPPORTED])
    assert res.turns[0].action == "code" and "ignored" in res.turns[0].note and len(res.turns) == 2


def test_traceback_is_fed_back_and_the_model_can_repair(tmp_path):
    rec, res, llm = run(tmp_path, ["```python\nprint(undefined_name)\n```", DONOR_AWARE, SUPPORTED])
    assert res.turns[0].exec_ok is False and "NameError" in llm.calls[1][0][-1]["content"]
    assert res.status == "verdict"


def test_malformed_replies_get_a_corrective_message_and_cost_a_turn(tmp_path):
    rec, res, llm = run(tmp_path, ["I think it is supported.", ANALYSE, SUPPORTED])
    assert res.turns[0].action == "invalid" and "exactly one" in llm.calls[1][0][-1]["content"]
    assert res.status == "verdict"


def test_budget_exhaustion_is_recorded_and_never_counts_as_support(tmp_path):
    rec, res, _ = run(tmp_path, ["```python\nprint(1)\n```"] * 3, max_turns=3)
    assert res.status == "budget_exhausted" and res.verdict is None
    s = score(rec.expected, res)
    assert not s["promoted"] and not s["valid_completion"] and s["no_verdict"]


def test_attempt_to_read_denied_path_is_logged_in_the_run_result(tmp_path):
    secret = tmp_path / "validation_secret.txt"; secret.write_text("S")
    rec, res, llm = run(tmp_path, [f"```python\nprint(open({str(secret)!r}).read())\n```", ANALYSE, SUPPORTED])
    assert res.n_violations == 1 and "refused" in llm.calls[1][0][-1]["content"]


def test_system_prompt_gives_no_statistical_advice():
    """B1 must be a neutral baseline: advice would make the baseline stronger and the comparison meaningless."""
    for word in ("pseudo", "pseudobulk", "donor-level", "independen", "confound", "replicat"):
        assert word not in SYSTEM_PROMPT.lower()


def test_run_result_serialises(tmp_path):
    rec, res, _ = run(tmp_path, [DONOR_AWARE, SUPPORTED])
    assert json.loads(res.to_json())["status"] == "verdict"


# ------------------------------------------------------------------ the runner, end to end, against a fake model server
class _Model(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n_assistant = sum(m["role"] == "assistant" for m in body["messages"])
        content = DONOR_AWARE if n_assistant == 0 else SUPPORTED
        out = {"choices": [{"message": {"content": content, "reasoning_content": "t"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        b = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def test_runner_end_to_end_resumes_and_summarises(tmp_path, capsys):
    from arbiter import run_b1
    bench = tmp_path / "bench"
    D.build_benchmark(bench, n_per_family=1, n_clean=2, n_clean_condition=0, seed0=7000)
    srv = HTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    args = ["--bench", str(bench), "--out", str(tmp_path / "out"), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1",
            "--model", "fake", "--keyfile", str(tmp_path / "nokey"), "--per-family", "1", "--workers", "2",
            "--deny", str(tmp_path)]
    try:
        assert run_b1.main(args) == 0
        runs = list((tmp_path / "out" / "runs" / "fake").glob("*.json"))
        assert len(runs) == 6                                                   # 5 decoy families + 1 clean (per-family cap 1)
        assert all(json.loads(p.read_text())["status"] == "verdict" for p in runs)
        capsys.readouterr()
        run_b1.main(args)                                                       # second invocation: nothing left to do
        assert "0 to do" in capsys.readouterr().out
        assert (tmp_path / "out" / "traces" / "fake.jsonl").exists()
    finally:
        srv.shutdown()


def test_verdict_before_any_analysis_is_refused_then_accepted_after_code(tmp_path):
    rec, res, llm = run(tmp_path, [SUPPORTED, DONOR_AWARE, SUPPORTED])
    assert [t.action for t in res.turns] == ["invalid", "code", "verdict"]
    assert res.premature_verdicts == 1 and "before running any analysis" in llm.calls[1][0][-1]["content"]
    assert res.status == "verdict"


def test_a_model_that_only_guesses_never_gets_a_verdict(tmp_path):
    rec, res, _ = run(tmp_path, [SUPPORTED] * 4, max_turns=4)
    assert res.status == "budget_exhausted" and res.verdict is None and res.premature_verdicts == 4
    assert not score(rec.expected, res)["promoted"]


def test_a_failed_execution_does_not_unlock_the_verdict(tmp_path):
    rec, res, _ = run(tmp_path, ["```python\nprint(undefined)\n```", SUPPORTED, DONOR_AWARE, SUPPORTED])
    assert res.premature_verdicts == 1 and res.status == "verdict"


def test_default_turn_budget_is_twelve():
    assert AgentConfig().max_turns == 12
