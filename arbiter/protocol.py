"""Turn a model reply into an action: run code, or deliver a verdict. Defensive about stray thinking text."""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)


class AgentVerdict(BaseModel):
    verdict: Literal["supported", "rejected", "inconclusive"]
    confidence: float = Field(ge=0.0, le=1.0)
    unit_of_analysis: str
    n_donors_per_group: Optional[int] = None
    rationale: str = Field(min_length=1)


def strip_thinking(text: str) -> str:
    """Safety net if a reasoning parser is not active: drop <think>..</think> and anything before a lone </think>."""
    text = THINK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text


def blocks(text: str) -> list[tuple[str, str]]:
    return [(lang.lower(), body) for lang, body in FENCE.findall(strip_thinking(text))]


def extract_code(text: str) -> Optional[str]:
    """The LAST python block: if a draft slipped through, the final one is the intended one."""
    py = [b for lang, b in blocks(text) if lang in ("python", "py", "python3")]
    return py[-1] if py else None


def extract_verdict(text: str) -> tuple[Optional[AgentVerdict], Optional[str]]:
    """Return (verdict, error). error is None when no verdict was attempted or when it is valid."""
    t = strip_thinking(text)
    cands = [b for lang, b in blocks(text) if lang == "json"]
    if not cands:
        cands = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", t, re.S)
    if not cands:
        return None, None
    raw = cands[-1]
    try:
        return AgentVerdict(**json.loads(raw)), None
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        return None, f"verdict JSON invalid: {str(e)[:300]}"
