"""50-item cache-placement sanity check.

The user runs this file directly on the Kaggle GPU. No other script runs the
50-item, three-seed, two-placement ledger. It reads model and engine YAML
and writes results/jpri/sanity/<UTC stamp>/summary.json plus turns.csv.
Columns include conversation_id, cached_tokens, created_cache_tokens,
e_prefill_init, e_reprefill_invalidation, e_decode_active, e_wasted_branch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.items import select_latent_items  # noqa: E402
from benchmark.sanity import run_conversation, summarize  # noqa: E402
from metering.cache_telemetry import RequestCacheStats, parse_cached_tokens  # noqa: E402
from metering.config import load_engine, load_model, load_sanity_check, require_vram  # noqa: E402
from metering.joule_meter import JouleMeter  # noqa: E402
from metering.ledger import write_run_csv  # noqa: E402
from metering.probe import run_probe  # noqa: E402
from policy.placement import PLACEMENTS  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JPRI placement sanity check")
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run the configured sanity protocol (50 items, seeds 0 1 2, both placements).",
    )
    parser.add_argument("--model", default=None, help="Model config id, for example qwen2.5-7b-awq.")
    parser.add_argument("--n", type=int, default=None, help="Override the number of items.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL, including /v1.")
    parser.add_argument("--gpu", type=int, default=0, help="NVML GPU index the engine is using.")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the item count and placements. Do not contact the GPU or the engine.",
    )
    return parser.parse_args(argv)


def _chat(client, url: str, model: str, messages: list[dict[str, str]]) -> RequestCacheStats:
    payload = {"model": model, "messages": messages, "max_tokens": 1, "temperature": 0}
    started = time.perf_counter()
    response = client.post(url, json=payload)
    response.raise_for_status()
    stats = parse_cached_tokens(response.json())
    stats.total_s = time.perf_counter() - started
    return stats


def _tokenize(client, origin: str, model: str, messages: list[dict[str, str]]) -> list[int]:
    response = client.post(f"{origin}/tokenize", json={"model": model, "messages": messages})
    response.raise_for_status()
    body = response.json()
    tokens = body.get("tokens") or body.get("token_ids")
    if not isinstance(tokens, list):
        raise RuntimeError("tokenize response has no token list")
    return [int(token) for token in tokens]


def _warmup(client, url: str, model: str, n: int) -> None:
    messages = [{"role": "user", "content": "Say the word ping and nothing else."}]
    for _ in range(n):
        _chat(client, url, model, messages)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_sanity_check()
    n = config.n if args.n is None else args.n
    seeds = list(config.seeds if args.seeds is None else args.seeds)
    model_id = args.model or config.model
    model = load_model(model_id)
    engine = load_engine(config.engine)
    base_url = (args.base_url or engine.base_url).rstrip("/")
    origin = base_url[: -len(engine.openai_path)] if base_url.endswith(engine.openai_path) else base_url
    items = select_latent_items(n)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "n": len(items),
                    "seeds": seeds,
                    "placements": list(PLACEMENTS),
                    "model": model.hf_id,
                    "requests": len(items) * len(seeds) * len(PLACEMENTS) * 2,
                    "human_validated": False,
                },
                indent=2,
            )
        )
        return 0

    import httpx

    probe = run_probe(idle_s=1.0, interval_s=0.5)
    if not probe.get("ok"):
        print(json.dumps(probe, indent=2), file=sys.stderr)
        print("NVML probe failed. Run this script on the GPU machine.", file=sys.stderr)
        return 1
    require_vram(model, float(probe["vram_gb"]))

    chat_url = f"{base_url}/chat/completions"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.results_dir or config.results_dir) / "sanity" / stamp
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ledgers = []
    clock_lock: dict = {"attempted": False}
    with httpx.Client(timeout=180.0) as client:
        _warmup(client, chat_url, model.hf_id, config.warmup_prompts)
        with JouleMeter(poll_s=config.poll_ms / 1000.0, gpu_indices=[args.gpu]) as meter:
            meter.measure_idle(config.idle_baseline_s)
            clock_lock = meter.lock_clocks() if config.lock_clocks else {"attempted": False}
            for seed in seeds:
                for index, item in enumerate(items, start=1):
                    for placement in PLACEMENTS:
                        ledger = run_conversation(
                            item,
                            seed=seed,
                            placement=placement,
                            request_fn=lambda messages: _chat(client, chat_url, model.hf_id, messages),
                            meter=meter,
                            tokenize_fn=lambda messages: _tokenize(client, origin, model.hf_id, messages),
                        )
                        ledgers.append(ledger)
                        edit = ledger.turns[1]
                        print(
                            f"s{seed} {index}/{len(items)} {placement:6} "
                            f"cached {edit.cached_tokens:5} created {edit.created_cache_tokens:5} "
                            f"reprefill_j {edit.e_reprefill_invalidation:8.2f}",
                            flush=True,
                        )

    summary = summarize(ledgers, seeds)
    summary.update(
        {
            "stamp": stamp,
            "model_id": model.id,
            "hf_id": model.hf_id,
            "n": len(items),
            "seeds": seeds,
            "probe": probe,
            "clock_lock": clock_lock,
            "item_ids": [str(item["id"]) for item in items],
            "base_url": base_url,
        }
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_run_csv(out_dir / "turns.csv", ledgers)
    print(json.dumps(summary["by_placement"], indent=2))
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
