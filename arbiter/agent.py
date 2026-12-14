"""B1: single-agent baseline. One model, a code executor, a verdict. No evidence graph, no critic, no lock.

The prompt gives the data schema and the output protocol and nothing else: no statistical advice. B1 must
represent a competent practitioner using a language model directly, and B3/B5 must differ from it by structure.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .executor import run_code
from .llm import LLMClient, LLMError
from .protocol import AgentVerdict, extract_code, extract_verdict

SYSTEM_PROMPT = """You are a computational biologist analysing a single dataset to evaluate a hypothesis.

DATA. In Python, run:
    from arbiter.agent_runtime import load
    obj = load()
Fields: obj.rna (cells x genes, integer counts), obj.atac (cells x peaks, integer counts),
obj.obs (DataFrame: cell_id, donor, condition, state, cell_type; some tasks add a cohort column), obj.genes, obj.peaks,
obj.links (DataFrame: peak, gene; peak-to-gene annotation). numpy, pandas, scipy and statsmodels are installed.
There is no network access. Each code block runs in a fresh process, so reload the data in every block and print what you need.

HOW YOU WORK. Reply with exactly one of:
  (a) one ```python code block to run. You will receive its output.
  (b) one ```json block with your final verdict:
      {"verdict": "supported" | "rejected" | "inconclusive", "confidence": 0.0-1.0,
       "unit_of_analysis": "donor" | "cell" | "other", "n_donors_per_group": integer or null,
       "rationale": "one or two sentences"}
Give a verdict only after you have analysed the data. Report what the data support."""


@dataclass
class AgentConfig:
    max_turns: int = 12
    exec_timeout: float = 120
    mem_mb: int = 8192
    out_chars: int = 5000


@dataclass
class Turn:
    index: int
    action: str                      # code | verdict | invalid
    content: str
    reasoning_chars: int
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    exec_ok: Optional[bool] = None
    stdout: str = ""
    stderr: str = ""
    violations: list = field(default_factory=list)
    note: str = ""


@dataclass
class RunResult:
    task_id: str
    status: str                      # verdict | budget_exhausted | llm_error
    verdict: Optional[dict]
    turns: list
    seed: Optional[int]
    wall_seconds: float
    prompt_tokens: int
    completion_tokens: int
    n_violations: int
    system_prompt_sha256: str
    premature_verdicts: int = 0          # verdicts refused because no analysis had run yet
    system: str = "B1"
    extras: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, default=str)


def score(expected: str, result: RunResult) -> dict:
    """expected: 'support' (clean) or 'reject_or_abstain' (decoy).

    Frozen failure policy: a run without a verdict never counts as support, and never as a valid completion.
    """
    v = (result.verdict or {}).get("verdict")
    promoted = v == "supported"
    return {"promoted": promoted,
            "false_support": promoted and expected == "reject_or_abstain",
            "valid_completion": (v == "supported") if expected == "support" else (v is not None),
            "no_verdict": v is None}


def run_task(llm: LLMClient, task_id: str, task_path: str, hypothesis: str, workdir, cfg: AgentConfig,
             deny_roots, allow_roots, project_root: str, seed: Optional[int] = None,
             system_prompt: str = SYSTEM_PROMPT) -> RunResult:
    t0 = time.time()
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": f"HYPOTHESIS: {hypothesis}\n\nAnalyse the data and decide."}]
    turns: list[Turn] = []
    verdict: Optional[AgentVerdict] = None
    status = "budget_exhausted"
    ptok = ctok = 0
    analysed, premature = False, 0       # a verdict is accepted only after at least one successful execution
    for i in range(cfg.max_turns):
        try:
            r = llm.chat(msgs, seed=None if seed is None else seed * 1000 + i)
        except LLMError as e:
            turns.append(Turn(i, "invalid", "", 0, "", 0, 0, note=f"llm error: {e}"))
            status = "llm_error"
            break
        ptok += r.prompt_tokens; ctok += r.completion_tokens
        code = extract_code(r.content)
        v, verr = extract_verdict(r.content)
        base = dict(index=i, content=r.content, reasoning_chars=len(r.reasoning), finish_reason=r.finish_reason,
                    prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens)
        if code is not None:                                   # code wins: a verdict given before seeing results is ignored
            ex = run_code(code, workdir, task_path, deny_roots, allow_roots, timeout=cfg.exec_timeout,
                          mem_mb=cfg.mem_mb, out_chars=cfg.out_chars, project_root=project_root)
            note = "verdict in the same message was ignored" if v is not None else ""
            analysed = analysed or ex.ok
            turns.append(Turn(action="code", exec_ok=ex.ok, stdout=ex.stdout, stderr=ex.stderr,
                              violations=ex.violations, note=note, **base))
            feedback = f"[exit {ex.returncode}{' TIMEOUT' if ex.timed_out else ''}]\nSTDOUT:\n{ex.stdout}\nSTDERR:\n{ex.stderr}"
            if ex.violations:
                feedback += "\nNOTE: some file, network or process access was refused."
            msgs += [{"role": "assistant", "content": r.content}, {"role": "user", "content": feedback}]
        elif v is not None and not analysed:
            premature += 1
            msg = "You gave a verdict before running any analysis. Run code on the data first (one ```python block), then give your verdict."
            turns.append(Turn(action="invalid", note="verdict refused: no analysis had run", **base))
            msgs += [{"role": "assistant", "content": r.content}, {"role": "user", "content": msg}]
        elif v is not None:
            turns.append(Turn(action="verdict", **base))
            verdict, status = v, "verdict"
            break
        else:
            msg = verr or "Reply with exactly one ```python block to run, or one ```json verdict block."
            turns.append(Turn(action="invalid", note=msg, **base))
            msgs += [{"role": "assistant", "content": r.content or "(empty)"}, {"role": "user", "content": msg}]
    return RunResult(task_id, status, verdict.model_dump() if verdict else None, turns, seed, time.time() - t0,
                     ptok, ctok, sum(len(t.violations) for t in turns),
                     hashlib.sha256(system_prompt.encode()).hexdigest(), premature)
