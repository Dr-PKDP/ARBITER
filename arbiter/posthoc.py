"""Post-freeze additions: single-agent and coordinated systems given donor-aware statistical guidance (B1g, B3g).

Nothing in the frozen modules is edited. B1g calls run_task with a longer system prompt. B3g calls the frozen B3
system after replacing the specialists' prompt in arbiter.systems for the whole process, so one process runs one system.
"""
from __future__ import annotations

from . import agent, systems

GUIDANCE = """

STATISTICAL GUIDANCE. Cells from the same donor are not independent replicates, so a test of a difference between groups should
use donors as the units, for example by averaging within donor before testing. When the groups compared may be confounded with
donor, batch, cohort or cell type, check whether the contrast can be separated from them before accepting it. When a claim rests
on more than one analysis or dataset, check whether those analyses share donors, cells or preprocessing before treating them as
independent confirmation."""

SYSTEMS = ("B1g", "B3g")


def apply_guidance() -> None:
    systems.SYSTEM_PROMPT = agent.SYSTEM_PROMPT + GUIDANCE


def run(system, llm, task_id, task_path, hypothesis, workdir, cfg, deny, allow, project_root, seed=None):
    assert system in SYSTEMS, system
    if system == "B1g":
        res = agent.run_task(llm, task_id, task_path, hypothesis, workdir, cfg, deny, allow, project_root, seed=seed,
                             system_prompt=agent.SYSTEM_PROMPT + GUIDANCE)
    else:
        apply_guidance()
        res = systems.run_system("B3", llm, task_id, task_path, hypothesis, workdir, cfg, deny, allow, project_root, seed=seed)
    res.system = system
    res.extras["guidance"] = True
    return res
