"""Minimal OpenAI-compatible chat client (stdlib only) with retries and a JSONL call trace."""
from __future__ import annotations

import fcntl
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


class LLMError(RuntimeError):
    pass


@dataclass
class Reply:
    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency: float


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int = 4096, temperature: float = 0.6,
                 top_p: float = 0.95, timeout: float = 900, retries: int = 3,
                 trace_path: Optional[str] = None, sleep: Callable[[float], None] = time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model
        self.max_tokens, self.temperature, self.top_p = max_tokens, temperature, top_p
        self.timeout, self.retries, self.sleep = timeout, retries, sleep
        self.trace_path = Path(trace_path) if trace_path else None

    def chat(self, messages: list[dict], seed: Optional[int] = None) -> Reply:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "top_p": self.top_p}
        if seed is not None:
            body["seed"] = int(seed)
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                req = urllib.request.Request(self.url, data, {"Content-Type": "application/json",
                                                              "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                m = out["choices"][0]["message"]
                reply = Reply(content=m.get("content") or "",
                              reasoning=m.get("reasoning_content") or m.get("reasoning") or "",
                              finish_reason=out["choices"][0].get("finish_reason") or "",
                              prompt_tokens=int(out.get("usage", {}).get("prompt_tokens", 0)),
                              completion_tokens=int(out.get("usage", {}).get("completion_tokens", 0)),
                              latency=time.time() - t0)
                self._trace(messages, body, reply)
                return reply
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500:
                    raise LLMError(f"HTTP {e.code}: {e.read()[:300]!r}") from e      # our fault; do not retry
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError) as e:
                last = e
            self.sleep(min(2 ** attempt, 20))
        raise LLMError(f"request failed after {self.retries + 1} attempts: {last!r}")

    def _trace(self, messages, body, reply: Reply) -> None:
        if not self.trace_path:
            return
        rec = {"ts": time.time(), "model": self.model, "seed": body.get("seed"),
               "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
               "n_messages": len(messages), "content": reply.content, "reasoning_chars": len(reply.reasoning),
               "finish_reason": reply.finish_reason, "prompt_tokens": reply.prompt_tokens,
               "completion_tokens": reply.completion_tokens, "latency": round(reply.latency, 3)}
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.trace_path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(rec) + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
