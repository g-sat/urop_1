"""Chat client for an OpenAI-compatible server.

Called by src/ambcache/experiments/phase0.py. Tests pass a mock base URL.
The response fields used are choices[0].message.content and usage, including
usage.prompt_tokens_details.cached_tokens. Nothing is written to disk.
"""

from __future__ import annotations

import time
from typing import Any

import httpx


class ChatClient:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(f"{self.base_url}/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
        usage = body.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        message = ((body.get("choices") or [{}])[0] or {}).get("message") or {}
        return {
            "output": str(message.get("content") or ""),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": time.perf_counter() - started,
        }
