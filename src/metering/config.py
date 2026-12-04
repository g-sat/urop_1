"""Pydantic models for YAML configs under configs/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


class SanityCheckConfig(BaseModel):
    n: int = 50
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    warmup_prompts: int = 10
    poll_ms: int = 10
    engine: str = "vllm"
    model: str = "qwen2.5-7b"
    results_dir: str = "results/jpri"
    idle_baseline_s: float = 5.0
    lock_clocks: bool = True
    strict_clock_lock: bool = False


class EngineConfig(BaseModel):
    name: str
    host: str = "127.0.0.1"
    port: int
    enable_prefix_caching: bool = True
    enable_prompt_tokens_details: bool = True
    radix_attention: bool = False
    extra_args: list[str] = Field(default_factory=list)
    metrics_path: str = "/metrics"
    openai_path: str = "/v1"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}{self.openai_path}"

    @property
    def metrics_url(self) -> str:
        return f"http://{self.host}:{self.port}{self.metrics_path}"


class ModelConfig(BaseModel):
    id: str
    hf_id: str
    dtype: str = "float16"
    quantization: str | None = None
    min_vram_gb: float
    max_model_len: int = 8192
    notes: str = ""


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def load_sanity_check(path: Path | None = None) -> SanityCheckConfig:
    p = path or (CONFIGS_DIR / "sanity_check.yaml")
    return SanityCheckConfig.model_validate(load_yaml(p))


def load_engine(name: str) -> EngineConfig:
    p = CONFIGS_DIR / "engines" / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Unknown engine config: {name} ({p})")
    return EngineConfig.model_validate(load_yaml(p))


def load_model(model_id: str) -> ModelConfig:
    p = CONFIGS_DIR / "models" / f"{model_id}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Unknown model config: {model_id} ({p})")
    return ModelConfig.model_validate(load_yaml(p))


def require_vram(model: ModelConfig, detected_vram_gb: float) -> None:
    """Stop if the GPU is too small. Never silently switch models.

    Called by scripts/run_sanity_check.py after the NVML probe. NVML reports
    bytes, so a 16 GB T4 often reads 15.0. One gigabyte of slack covers that
    and still rejects a card a full gigabyte under the configured minimum.
    """
    if detected_vram_gb + 1.0 < model.min_vram_gb:
        awq_hint = (
            " Pass --model qwen2.5-7b-awq for a T4 16 GB."
            if model.id == "qwen2.5-7b"
            else ""
        )
        raise RuntimeError(
            f"Model {model.id} requires >= {model.min_vram_gb} GB VRAM; "
            f"probe reports {detected_vram_gb:.1f} GB.{awq_hint} "
            "The run will not switch models automatically."
        )
