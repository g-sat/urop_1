"""Item and Phase 0 config schemas.

Loaded by src/ambcache/data/loader.py and scripts/run_phase0.py.
No existing schema has true_reading plus followup_gold keyed by A and B.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class EvidenceTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Item(BaseModel):
    id: str
    evidence_turns: list[EvidenceTurn]
    question: str
    readings: dict[Literal["A", "B"], str]
    shared_answer: str
    true_reading: Literal["A", "B"]
    followup: str
    followup_gold: dict[Literal["A", "B"], str]
    source: Literal["authored", "generated", "ambigqa"]
    validated: bool = False
    annotators: list[str] = Field(default_factory=list)

    def wrong_reading(self) -> Literal["A", "B"]:
        return "B" if self.true_reading == "A" else "A"


class ModelSpec(BaseModel):
    id: str
    hf_id: str
    base_url: str
    dtype: str = "float16"
    quantization: str | None = None
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9


class Phase0Config(BaseModel):
    experiment: str = "phase0_contamination"
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 32
    items_path: str | None = None
    authored_n: int = 50
    models: list[ModelSpec]
    launch_server: bool = False
    k_grid: list[int] = Field(default_factory=lambda: [1, 2, 3])
    d_grid: list[int] = Field(default_factory=lambda: [0, 2, 5, 10])
    include_delete_mark: bool = False
    fillers_path: str = "data/ambcache/fillers.jsonl"
    bootstrap_resamples: int = 10_000
    go_min_points: float = 5.0
    enable_judge: bool = False
    judge_model: str | None = None
    results_dir: str = "results"
    request_timeout_s: float = 120.0
    record_hardware: bool = True

    @field_validator("k_grid", "d_grid")
    @classmethod
    def _positive(cls, values: list[int]) -> list[int]:
        if not values or any(value < 0 for value in values):
            raise ValueError("grid values must be nonnegative and non-empty")
        return values


def load_phase0_config(path: Path) -> Phase0Config:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return Phase0Config.model_validate(raw)
