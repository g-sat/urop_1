"""Prefix-cache token counts from engine usage blocks and /metrics."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

VLLM_QUERY_NAMES = (
    "vllm:prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_queries_total",
    "prefix_cache_queries_total",
)
VLLM_HIT_NAMES = (
    "vllm:prefix_cache_hits_total",
    "vllm:gpu_prefix_cache_hits_total",
    "prefix_cache_hits_total",
)
SGLANG_HIT_RATE_NAMES = (
    "sglang:cache_hit_rate",
    "sglang:prefix_cache_hit_rate",
    "cache_hit_rate",
)


@dataclass
class RequestCacheStats:
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    source: str
    ttft_s: float | None = None
    total_s: float | None = None
    created_cache_tokens: int | None = None

    @property
    def new_prefill_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.cached_tokens is None:
            return None
        return max(0, self.prompt_tokens - self.cached_tokens)


@dataclass
class MetricsSnapshot:
    raw_found: dict[str, float]
    query_name: str | None
    hit_name: str | None
    hit_rate_name: str | None
    queries: float | None
    hits: float | None
    hit_rate: float | None


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {}


def parse_cached_tokens(payload: Any) -> RequestCacheStats:
    """Read prompt / cached tokens from a vLLM or SGLang chat completion body."""
    body = _as_dict(payload)
    usage = _as_dict(body.get("usage") or {})
    if not usage and "prompt_tokens" in body:
        usage = body
    prompt = _first_int(usage, ("prompt_tokens", "prompt_token_count", "input_tokens"))
    completion = _first_int(usage, ("completion_tokens", "output_tokens"))
    cached = _first_int(
        usage,
        (
            "cached_tokens",
            "prompt_cached_tokens",
            "prefix_cached_tokens",
            "cache_tokens",
        ),
    )
    details = _as_dict(usage.get("prompt_tokens_details") or usage.get("input_tokens_details"))
    if cached is None:
        cached = _first_int(details, ("cached_tokens", "cache_tokens"))
    meta = _as_dict(body.get("meta_info") or body.get("meta"))
    if cached is None:
        cached = _first_int(meta, ("cached_tokens", "hit_tokens", "prefix_cached_tokens"))
    created = _first_int(details, ("created_cache_tokens",))
    if created is None:
        created = _first_int(usage, ("created_cache_tokens",))
    source = "none"
    if cached is not None:
        if details.get("cached_tokens") is not None or details.get("cache_tokens") is not None:
            source = "usage.prompt_tokens_details.cached_tokens"
        elif "cached_tokens" in usage:
            source = "usage.cached_tokens"
        elif meta:
            source = "meta_info.cached_tokens"
        else:
            source = "usage"
    return RequestCacheStats(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=cached,
        source=source,
        created_cache_tokens=created,
    )


def _first_int(d: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return int(d[k])
            except (TypeError, ValueError):
                continue
    return None


def parse_prometheus_metrics(text: str) -> MetricsSnapshot:
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        name = name.split("{", 1)[0]
        try:
            values[name] = float(rest.strip().split()[0])
        except (ValueError, IndexError):
            continue

    def _pick(candidates: tuple[str, ...]) -> tuple[str | None, float | None]:
        for n in candidates:
            if n in values:
                return n, values[n]
        return None, None

    q_name, queries = _pick(VLLM_QUERY_NAMES)
    h_name, hits = _pick(VLLM_HIT_NAMES)
    r_name, rate = _pick(SGLANG_HIT_RATE_NAMES)
    if rate is None and queries and queries > 0 and hits is not None:
        rate = hits / queries
        r_name = f"{h_name}/{q_name}" if h_name and q_name else None
    return MetricsSnapshot(
        raw_found={k: values[k] for k in values if "cache" in k.lower() or "prefix" in k.lower()},
        query_name=q_name,
        hit_name=h_name,
        hit_rate_name=r_name,
        queries=queries,
        hits=hits,
        hit_rate=rate,
    )


class CacheTelemetry:
    def __init__(self, base_url: str, metrics_url: str, timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.metrics_url = metrics_url
        self.timeout_s = timeout_s
        self.last_metrics: MetricsSnapshot | None = None

    def scrape_metrics(self, client: httpx.Client | None = None) -> MetricsSnapshot:
        own = client is None
        client = client or httpx.Client(timeout=self.timeout_s)
        try:
            resp = client.get(self.metrics_url)
            resp.raise_for_status()
            snap = parse_prometheus_metrics(resp.text)
            self.last_metrics = snap
            return snap
        finally:
            if own:
                client.close()

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        client: httpx.Client | None = None,
        extra_body: dict[str, Any] | None = None,
        time_fn=time.perf_counter,
    ) -> tuple[str, RequestCacheStats]:
        """Send one streaming chat request. TTFT is send-to-first-chunk on this client."""
        own = client is None
        client = client or httpx.Client(timeout=self.timeout_s)
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if extra_body:
            payload.update(extra_body)
        t_send = time_fn()
        ttft: float | None = None
        chunks: list[str] = []
        usage_payload: dict[str, Any] = {}
        try:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for line in _iter_sse_lines(resp.iter_lines()):
                    if ttft is None:
                        ttft = time_fn() - t_send
                    if line == "[DONE]":
                        break
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage"):
                        usage_payload = obj
                    choices = obj.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        chunks.append(delta)
            total = time_fn() - t_send
            stats = parse_cached_tokens(usage_payload)
            stats.ttft_s = ttft
            stats.total_s = total
            return "".join(chunks), stats
        finally:
            if own:
                client.close()


def _iter_sse_lines(lines: Iterator[str]) -> Iterator[str]:
    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        yield line[5:].strip()
