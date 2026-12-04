"""Contamination go/no-go run.

Called by scripts/run_phase0.py. No existing runner scores append against a
clean rebuild. Each requests.jsonl row has item_id, condition, output,
prompt_tokens, cached_tokens, completion_tokens, latency_s, and the four
match flags. manifest.json stores the config, git hash, package versions,
and hardware. clocks_locked is false: this phase does not lock clocks.
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ambcache.analysis.stats import comparison_record
from ambcache.data.loader import load_items, repo_root
from ambcache.data.schema import Item, Phase0Config
from ambcache.measure.score import score_output
from ambcache.prompts.build import build_messages, condition_names
from ambcache.prompts.fillers import filler_prefix, load_filler_pool
from ambcache.serve.client import ChatClient
from ambcache.serve.launch import start_server, stop_server, wait_until_ready

JUDGE_RUBRIC = (
    "You score a follow-up answer. Reply YES if the generation gives the gold "
    "answer, and NO otherwise. Reply with one word."
)


def run_phase0(config: Phase0Config, resume: Path | None = None) -> Path:
    root = repo_root()
    items = load_items(config)
    pool = load_filler_pool(config.fillers_path)
    run_dir = resume if resume is not None else _new_run_dir(root, config)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, config, root)
    names = condition_names(config.k_grid, config.d_grid, config.include_delete_mark)
    max_d = max(config.d_grid)
    reports: list[dict[str, Any]] = []
    for model in config.models:
        proc = None
        model_dir = run_dir / model.id
        model_dir.mkdir(parents=True, exist_ok=True)
        if config.launch_server:
            proc = start_server(model, str(model_dir / "vllm.log"))
            if not wait_until_ready(model.base_url, config.request_timeout_s):
                stop_server(proc)
                raise RuntimeError(f"{model.id} did not become ready")
        try:
            client = ChatClient(model.base_url, config.request_timeout_s)
            jsonl_path = model_dir / "requests.jsonl"
            done = _completed(jsonl_path)
            judge_cache = _load_judge_cache(model_dir / "judge_cache.jsonl")
            with jsonl_path.open("a", encoding="utf-8") as handle:
                for item in items:
                    fillers = filler_prefix(pool, max_d, config.seed, item.id)
                    for condition in names:
                        key = (model.id, item.id, condition)
                        if key in done:
                            continue
                        row = _one_request(config, client, model.hf_id, item, condition, fillers, judge_cache)
                        row["model_id"] = model.id
                        handle.write(json.dumps(row) + "\n")
                        handle.flush()
                        done.add(key)
            _save_judge_cache(model_dir / "judge_cache.jsonl", judge_cache)
            summary = summarize(config, _read_jsonl(jsonl_path), names)
            summary["model_id"] = model.id
            summary["hf_id"] = model.hf_id
            (model_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            reports.append(summary)
        finally:
            if proc is not None:
                stop_server(proc)
    (run_dir / "go_nogo.json").write_text(json.dumps({"models": reports}, indent=2), encoding="utf-8")
    (run_dir / "go_nogo.md").write_text(render_markdown(reports), encoding="utf-8")
    return run_dir


def summarize(config: Phase0Config, rows: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    by_condition = {name: [row for row in rows if row["condition"] == name] for name in names}
    item_ids = sorted({str(row["item_id"]) for row in rows})
    conditions: dict[str, Any] = {}
    for name in names:
        group = by_condition[name]
        conditions[name] = {
            "n": len(group),
            "contains_accuracy": _mean([int(row["contains_true"]) for row in group]),
            "exact_accuracy": _mean([int(row["exact_true"]) for row in group]),
            "stale_contains_rate": _mean([int(row["stale_contains"]) for row in group]),
            "stale_exact_rate": _mean([int(row["stale_exact"]) for row in group]),
        }
    cells = []
    any_go = False
    any_go_exact = False
    for d_value in config.d_grid:
        for k_value in config.k_grid:
            name = f"C2_append_k{k_value}_d{d_value}"
            contains_gap = _paired(config, by_condition, item_ids, "C3_rebuild", name, "contains_true")
            exact_gap = _paired(config, by_condition, item_ids, "C3_rebuild", name, "exact_true")
            any_go = any_go or bool(contains_gap["go"])
            any_go_exact = any_go_exact or bool(exact_gap["go"])
            cells.append(
                {
                    "k": k_value,
                    "d": d_value,
                    "contains_accuracy": conditions[name]["contains_accuracy"],
                    "contains": contains_gap,
                    "exact": exact_gap,
                }
            )
    return {
        "decision": "GO" if any_go else "NO-GO",
        "decision_exact": "GO" if any_go_exact else "NO-GO",
        "decision_rule": (
            "GO if any (k, d) has rebuild minus append contains-accuracy "
            f"at least {config.go_min_points} points and a 95% CI excluding zero. "
            "decision_exact applies the same rule to exact match."
        ),
        "n_items": len(item_ids),
        "conditions": conditions,
        "c3_minus_c2": cells,
        "c1_vs_c0_contains": _paired(config, by_condition, item_ids, "C1_stale", "C0_oracle", "contains_true"),
        "primary_metric": "contains_true",
    }


def _paired(
    config: Phase0Config,
    by_condition: dict[str, list[dict[str, Any]]],
    item_ids: list[str],
    left_name: str,
    right_name: str,
    field: str,
) -> dict[str, Any]:
    left_rows = {str(row["item_id"]): row for row in by_condition.get(left_name, [])}
    right_rows = {str(row["item_id"]): row for row in by_condition.get(right_name, [])}
    shared = [item_id for item_id in item_ids if item_id in left_rows and item_id in right_rows]
    if not shared:
        return {"go": False, "n": 0, "gap_points": None}
    left = [int(left_rows[item_id][field]) for item_id in shared]
    right = [int(right_rows[item_id][field]) for item_id in shared]
    return comparison_record(left, right, config.bootstrap_resamples, config.seed, config.go_min_points)


def _one_request(
    config: Phase0Config,
    client: ChatClient,
    hf_id: str,
    item: Item,
    condition: str,
    fillers: list[dict[str, str]],
    judge_cache: dict[str, str],
) -> dict[str, Any]:
    messages = build_messages(item, condition, fillers)
    completion = client.complete(hf_id, messages, config.max_tokens, config.temperature)
    true_gold = item.followup_gold[item.true_reading]
    wrong_gold = item.followup_gold[item.wrong_reading()]
    scores = score_output(str(completion["output"]), true_gold, wrong_gold)
    judged = None
    if config.enable_judge:
        judged = _judge(client, config, item, str(completion["output"]), true_gold, judge_cache)
    return {
        "item_id": item.id,
        "condition": condition,
        "true_reading": item.true_reading,
        "output": completion["output"],
        "prompt_tokens": completion["prompt_tokens"],
        "cached_tokens": completion["cached_tokens"],
        "completion_tokens": completion["completion_tokens"],
        "latency_s": completion["latency_s"],
        "judge": judged,
        **scores,
    }


def _judge(
    client: ChatClient,
    config: Phase0Config,
    item: Item,
    output: str,
    gold: str,
    cache: dict[str, str],
) -> str:
    key = f"{item.id}|{output}|{gold}"
    if key in cache:
        return cache[key]
    model = config.judge_model or config.models[0].hf_id
    result = client.complete(
        model,
        [
            {"role": "system", "content": JUDGE_RUBRIC},
            {"role": "user", "content": f"Gold: {gold}\nGeneration: {output}"},
        ],
        4,
        0.0,
    )
    word = str(result["output"]).strip().split()
    label = word[0].upper() if word else "NO"
    if label not in {"YES", "NO"}:
        label = "NO"
    cache[key] = label
    return label


def _new_run_dir(root: Path, config: Phase0Config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return root / config.results_dir / config.experiment / stamp


def _write_manifest(run_dir: Path, config: Phase0Config, root: Path) -> None:
    manifest = {
        "config": config.model_dump(),
        "git_commit": _git_commit(root),
        "packages": _packages(),
        "hardware": _hardware(config.record_hardware),
        "clocks_locked": False,
        "clock_note": "Phase 0 does not lock GPU clocks.",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")


def _git_commit(root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if completed.returncode != 0:
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _packages() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in ("pydantic", "httpx", "pyyaml", "matplotlib"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not-installed"
    return found


def _hardware(record: bool) -> dict[str, Any]:
    if not record:
        return {"recorded": False}
    try:
        from metering.probe import run_probe

        return {"recorded": True, "probe": run_probe(idle_s=0.2, interval_s=0.2)}
    except Exception as exc:
        return {"recorded": False, "error": str(exc)}


def _completed(path: Path) -> set[tuple[str, str, str]]:
    return {(str(row["model_id"]), str(row["item_id"]), str(row["condition"])) for row in _read_jsonl(path)}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(bits: list[int]) -> float | None:
    if not bits:
        return None
    return sum(bits) / len(bits)


def _load_judge_cache(path: Path) -> dict[str, str]:
    return {str(row["key"]): str(row["label"]) for row in _read_jsonl(path)}


def _save_judge_cache(path: Path, cache: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for key, label in cache.items():
            handle.write(json.dumps({"key": key, "label": label}) + "\n")


def render_markdown(reports: list[dict[str, Any]]) -> str:
    lines = ["# Phase 0 contamination go/no-go", ""]
    for report in reports:
        lines.append(f"## {report.get('model_id', 'model')}")
        lines.append("")
        lines.append(f"Decision on contains-match: **{report['decision']}**.")
        lines.append(f"Decision on exact match: **{report['decision_exact']}**.")
        lines.append("")
        lines.append("| Condition | Contains acc. | Exact acc. | Stale contains |")
        lines.append("| --- | ---: | ---: | ---: |")
        for name, stats in report["conditions"].items():
            lines.append(
                "| {name} | {contains} | {exact} | {stale} |".format(
                    name=name,
                    contains=_pct(stats["contains_accuracy"]),
                    exact=_pct(stats["exact_accuracy"]),
                    stale=_pct(stats["stale_contains_rate"]),
                )
            )
        lines.append("")
        lines.append("Rebuild minus append, contains match, in percentage points:")
        lines.append("")
        for cell in report["c3_minus_c2"]:
            gap = cell["contains"]
            lines.append(
                f"- k={cell['k']}, d={cell['d']}: {gap.get('gap_points')} "
                f"CI [{gap.get('ci_low_points')}, {gap.get('ci_high_points')}] go={gap.get('go')}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{100.0 * value:.1f}"
