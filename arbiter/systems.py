"""B3 (coordinator + specialists, no framework) and B5 (B3 + mandatory checks, evidence tiers, verdict cap).

B1, B3 and B5 share: model, sampling, data access, executor, turn budget per specialist, verdict schema.
They differ by structure only. No system's prompt contains statistical advice; B5's framework supplies it as checks.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Optional

from pydantic import BaseModel, ValidationError

from .agent import SYSTEM_PROMPT, AgentConfig, RunResult, Turn, run_task
from .claims import ClaimSpec, parse_hypothesis
from .llm import LLMClient, LLMError
from .oracle import OracleResult, evaluate
from .protocol import AgentVerdict, blocks, extract_verdict, strip_thinking

COORD_PLAN_B3 = """You coordinate a small team analysing one dataset to evaluate a hypothesis.
Data fields available to the team: rna (cells x genes counts), atac (cells x peaks counts), obs (cell_id, donor, condition,
state, cell_type; some tasks add a cohort column), genes, peaks, links (peak-to-gene annotation).
Reply with one ```json block: {"subtasks": [{"specialist": "rna" or "atac", "instruction": "<what to evaluate>"}]}.
Use one or two subtasks. Each instruction must be a self-contained question a specialist can answer by analysing the data."""

CLAIM_SCHEMA = """The block must also contain a "claim" object describing precisely what the hypothesis asserts:
  "claim": {"features": ["G0","G1",...],            // the gene names the hypothesis refers to, expanded to a full list
            "group_col": "state" or "condition",     // the obs column that defines the contrast
            "hi": "<level expected higher>", "lo": "<level expected lower>",
            "scope": "average" or "every_donor",     // "every_donor" if the hypothesis says the effect holds in every donor / consistently across donors
            "replication": true or false,            // true if the hypothesis asserts the effect replicates in an independent cohort
            "include_atac": true or false}           // true if the hypothesis also asserts a change in accessibility at linked peaks"""

COORD_PLAN_B5 = COORD_PLAN_B3.replace(
    'Reply with one ```json block: {"subtasks": [{"specialist": "rna" or "atac", "instruction": "<what to evaluate>"}]}.',
    'A framework will audit your final claim with mandatory checks and may cap your verdict.\n'
    'Reply with one ```json block: {"claim": {...}, "subtasks": [{"specialist": "rna" or "atac", "instruction": "<what to evaluate>"}]}.') + "\n" + CLAIM_SCHEMA

COORD_SYNTH = """You coordinate a small team. You receive the hypothesis and the specialists' findings{extra}.
Decide the final verdict. Reply with one ```json block:
{"verdict": "supported" | "rejected" | "inconclusive", "confidence": 0.0-1.0,
 "unit_of_analysis": "donor" | "cell" | "other", "n_donors_per_group": integer or null, "rationale": "one or two sentences"}"""


class ClaimModel(BaseModel):
    features: list[str]
    group_col: str = "state"
    hi: str = "S1"
    lo: str = "S0"
    scope: str = "average"
    replication: bool = False
    include_atac: bool = False


def _json_blocks(text: str):
    out = [b for lang, b in blocks(text) if lang == "json"]
    if not out:
        out = re.findall(r"\{.*\}", strip_thinking(text), re.S)
    return out


def parse_plan(text: str, want_claim: bool):
    """Return (subtasks, ClaimModel|None, error)."""
    err = ""
    for raw in reversed(_json_blocks(text)):
        try:
            d = json.loads(raw)
            subs = [(str(x.get("specialist", "rna")).lower(), str(x["instruction"])) for x in d.get("subtasks", [])][:2]
            claim = ClaimModel(**d["claim"]) if want_claim else None
            if want_claim and claim is None:
                continue
            return subs, claim, None
        except (json.JSONDecodeError, KeyError, TypeError, ValidationError, AttributeError) as e:
            err = f"plan JSON invalid: {str(e)[:250]}"
    return [], None, "no valid ```json plan found" if not _json_blocks(text) else err


def validate_claim(obj, c: ClaimModel) -> list[str]:
    p = []
    missing = [g for g in c.features if g not in obj.genes]
    if not c.features or missing:
        p.append(f"unknown or empty feature list (missing: {missing[:5]})")
    if c.group_col not in obj.obs.columns:
        p.append(f"group_col '{c.group_col}' is not an obs column (columns: {list(obj.obs.columns)})")
    else:
        lv = set(obj.obs[c.group_col].unique())
        for x in (c.hi, c.lo):
            if x not in lv:
                p.append(f"level '{x}' not in obs['{c.group_col}'] (levels: {sorted(lv)})")
    if c.include_atac and not obj.links.gene.isin(c.features).any():
        p.append("include_atac is true but no peak in the link table is linked to these genes; set it to false unless the hypothesis asserts a change in accessibility at linked peaks")
    if c.scope not in ("average", "every_donor"):
        p.append("scope must be 'average' or 'every_donor'")
    if c.replication and "cohort" not in obj.obs.columns:
        p.append("replication=true but the data has no cohort column")
    return p


def _spec(c: ClaimModel) -> ClaimSpec:
    return ClaimSpec(features=c.features, group_col=c.group_col, hi=c.hi, lo=c.lo, scope=c.scope,
                     replication=c.replication, include_atac=c.include_atac)


def claim_fidelity(c: Optional[ClaimModel], hypothesis: str) -> dict:
    """Compare the model's claim to the benchmark's reference parse. Evaluation only; never shown to a system."""
    if c is None:
        return {"claim_exact": False}
    ref = parse_hypothesis(hypothesis)
    f = {"features": set(c.features) == set(ref.features), "group": (c.group_col, c.hi, c.lo) == (ref.group_col, ref.hi, ref.lo),
         "scope": c.scope == ref.scope, "replication": c.replication == ref.replication, "atac": c.include_atac == ref.include_atac}
    return {"claim_fields": f, "claim_exact": all(f.values())}


def _findings_text(findings) -> str:
    return "\n".join(f"[{role}] {instr}\n   -> verdict={v.get('verdict')} confidence={v.get('confidence')} unit={v.get('unit_of_analysis')}; "
                     f"{v.get('rationale')}" if v else f"[{role}] {instr}\n   -> no verdict reached" for role, instr, v in findings)


def run_system(system: str, llm: LLMClient, task_id: str, task_path: str, hypothesis: str, workdir, cfg: AgentConfig,
               deny_roots, allow_roots, project_root: str, seed: Optional[int] = None) -> RunResult:
    from pathlib import Path
    from .agent_runtime import load
    t0 = time.time()
    assert system in ("B3", "B5", "B5a", "B5c"), system
    want_claim = system in ("B5", "B5a", "B5c")          # B5 = audit shown + cap; B5a = audit shown, no cap; B5c = audit hidden, cap only
    show_audit = system in ("B5", "B5a")
    apply_cap = system in ("B5", "B5c")
    turns, ptok, ctok, viol, prem = [], 0, 0, 0, 0
    extras: dict = {"audit_shown": system in ("B5", "B5a"), "cap_applied": system in ("B5", "B5c")}
    sd = lambda i: None if seed is None else seed * 1000 + 500 + i
    n_calls = 0

    def call(msgs, action):
        nonlocal ptok, ctok, n_calls
        r = llm.chat(msgs, seed=sd(n_calls)); n_calls += 1
        ptok += r.prompt_tokens; ctok += r.completion_tokens
        turns.append(Turn(index=len(turns), action=action, content=r.content, reasoning_chars=len(r.reasoning),
                          finish_reason=r.finish_reason, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens))
        return r

    def done(status, verdict):
        return RunResult(task_id, status, verdict, turns, seed, time.time() - t0, ptok, ctok, viol,
                         hashlib.sha256((system + SYSTEM_PROMPT).encode()).hexdigest(), prem, system, extras)

    obj = None
    try:
        # ---- 1. plan (and, for B5, the structured claim)
        plan_sys = COORD_PLAN_B5 if want_claim else COORD_PLAN_B3
        msgs = [{"role": "system", "content": plan_sys}, {"role": "user", "content": f"HYPOTHESIS: {hypothesis}"}]
        subs, claim = [], None
        for attempt in range(3):
            r = call(msgs, "coordinator_plan")
            subs, claim, err = parse_plan(r.content, want_claim)
            problems = [err] if err else []
            if claim is not None:
                if obj is None:
                    obj = load(task_path)
                problems = validate_claim(obj, claim)
            if not problems and subs:
                break
            if not subs and not err:
                problems.append("provide at least one subtask")
            msgs += [{"role": "assistant", "content": r.content}, {"role": "user", "content": "Fix this and reply again with the full ```json block: " + "; ".join(problems)}]
            claim = None if problems else claim
        if not subs:
            subs = [("rna", hypothesis)]; extras["plan_fallback"] = True
        if want_claim and claim is None:
            extras["claim_missing"] = True
        if want_claim:
            extras.update(claim_fidelity(claim, hypothesis))

        # ---- 2. specialists: each is a code-executing analyst with its own turn budget
        findings = []
        for i, (role, instr) in enumerate(subs):
            role = role if role in ("rna", "atac") else "rna"
            sp = run_task(llm, f"{task_id}:{role}{i}", task_path, instr + f"\n\nFULL HYPOTHESIS (for context): {hypothesis}", Path(workdir) / f"{role}{i}", cfg, deny_roots, allow_roots,
                          project_root, seed=None if seed is None else seed * 10 + i,
                          system_prompt=SYSTEM_PROMPT + f"\n\nYou are the {role.upper()} specialist. Evaluate only the question you are given.")
            for t in sp.turns:
                t.index = len(turns); turns.append(t)
            ptok += sp.prompt_tokens; ctok += sp.completion_tokens; viol += sp.n_violations; prem += sp.premature_verdicts
            findings.append((role, instr, sp.verdict))

        # ---- 3. framework (B5 only): mandatory checks -> evidence graph -> tier
        fw = None
        if want_claim:
            fw = (evaluate(obj, _spec(claim)) if claim is not None else
                  OracleResult("inconclusive", 0, 0, 2, ["no valid structured claim was produced, so the claim could not be audited"], [], 0))
            extras.update({"framework_verdict": fw.verdict, "tier": fw.tier, "required_tier": fw.required_tier,
                           "independent_units": fw.n_independent_units, "naive_tier": fw.naive_tier,
                           "framework_reasons": (fw.contract_violations + fw.reasons)[:6]})

        # ---- 4. synthesis
        extra = ""
        body = f"HYPOTHESIS: {hypothesis}\n\nSPECIALIST FINDINGS:\n{_findings_text(findings)}"
        if fw is not None and show_audit:
            extra = " and the framework's audit"
            body += (f"\n\nFRAMEWORK AUDIT of your claim: verdict={fw.verdict}; evidence tier {fw.tier} (required {fw.required_tier}); "
                     f"independent evidence units={fw.n_independent_units}; issues: {'; '.join(fw.contract_violations + fw.reasons) or 'none'}. "
                     f"You may not return 'supported' unless the audit supports it.")
        msgs = [{"role": "system", "content": COORD_SYNTH.replace("{extra}", extra)}, {"role": "user", "content": body}]
        verdict: Optional[AgentVerdict] = None
        for attempt in range(3):
            r = call(msgs, "coordinator_synthesis")
            v, verr = extract_verdict(r.content)
            if v is not None:
                verdict = v; break
            msgs += [{"role": "assistant", "content": r.content or "(empty)"},
                     {"role": "user", "content": verr or "Reply with one ```json verdict block."}]
        if verdict is None:
            return done("budget_exhausted", None)

        # ---- 5. cap
        out = verdict.model_dump()
        if apply_cap and fw is not None and verdict.verdict == "supported" and fw.verdict != "supported":
            out["verdict"] = fw.verdict
            out["rationale"] = (out["rationale"] + " [framework cap: " + "; ".join(fw.contract_violations + fw.reasons)[:300] + "]")[:900]
            extras["capped"] = True
        return done("verdict", out)
    except LLMError as e:
        turns.append(Turn(len(turns), "invalid", "", 0, "", 0, 0, note=f"llm error: {e}"))
        return done("llm_error", None)
