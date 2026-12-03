from __future__ import annotations

import pytest

from metering.config import load_engine, load_model, load_sanity_check, require_vram


def test_yaml_configs_load() -> None:
    sc = load_sanity_check()
    assert sc.n == 50
    assert sc.model == "qwen2.5-7b"
    assert sc.poll_ms == 10
    assert sc.seeds == [0, 1, 2]
    eng = load_engine("vllm")
    assert "--enable-prefix-caching" in eng.extra_args
    m = load_model("qwen2.5-7b")
    assert m.min_vram_gb == 24
    awq = load_model("qwen2.5-7b-awq")
    assert awq.min_vram_gb == 16


def test_require_vram_does_not_switch() -> None:
    m = load_model("qwen2.5-7b")
    with pytest.raises(RuntimeError, match="qwen2.5-7b-awq"):
        require_vram(m, detected_vram_gb=16.0)
    require_vram(m, detected_vram_gb=24.0)
