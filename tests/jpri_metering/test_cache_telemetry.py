from __future__ import annotations

from metering.cache_telemetry import parse_cached_tokens, parse_prometheus_metrics


def test_vllm_prompt_tokens_details() -> None:
    body = {
        "usage": {
            "prompt_tokens": 128,
            "completion_tokens": 16,
            "prompt_tokens_details": {"cached_tokens": 96},
        }
    }
    stats = parse_cached_tokens(body)
    assert stats.prompt_tokens == 128
    assert stats.cached_tokens == 96
    assert stats.completion_tokens == 16
    assert stats.source == "usage.prompt_tokens_details.cached_tokens"
    assert stats.new_prefill_tokens == 32


def test_sglang_meta_info() -> None:
    body = {
        "usage": {"prompt_tokens": 64, "completion_tokens": 4},
        "meta_info": {"cached_tokens": 40},
    }
    stats = parse_cached_tokens(body)
    assert stats.cached_tokens == 40
    assert stats.source == "meta_info.cached_tokens"


def test_vllm_metrics_primary_names() -> None:
    text = """
# HELP vllm:prefix_cache_queries_total queries
vllm:prefix_cache_queries_total 10.0
vllm:prefix_cache_hits_total 7.0
"""
    snap = parse_prometheus_metrics(text)
    assert snap.query_name == "vllm:prefix_cache_queries_total"
    assert snap.hit_name == "vllm:prefix_cache_hits_total"
    assert abs(snap.hit_rate - 0.7) < 1e-9


def test_vllm_metrics_name_fallback() -> None:
    text = """
vllm:gpu_prefix_cache_queries_total 4.0
vllm:gpu_prefix_cache_hits_total 1.0
"""
    snap = parse_prometheus_metrics(text)
    assert snap.query_name == "vllm:gpu_prefix_cache_queries_total"
    assert abs((snap.hits or 0) - 1.0) < 1e-9


def test_sglang_hit_rate_metric() -> None:
    text = "sglang:cache_hit_rate 0.55\n"
    snap = parse_prometheus_metrics(text)
    assert snap.hit_rate_name == "sglang:cache_hit_rate"
    assert abs((snap.hit_rate or 0) - 0.55) < 1e-9
