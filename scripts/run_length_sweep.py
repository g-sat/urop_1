"""Sweep evidence length and fit C(L) = alpha L + beta L^2.

Called by the user on Kaggle and by scripts/kaggle_two_models.py. No existing
script varies tail length or calls theory.fit.fit_prefill on measured rows.
Reads configs/models/<id>.yaml and the authored latent items. Writes
results/jpri/sweep/<model>/<UTC>/summary.json and turns.csv.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_PIN = Path(__file__).resolve().parent / "pin_src.py"
_spec = importlib.util.spec_from_file_location("pin_src", _PIN)
assert _spec is not None and _spec.loader is not None
_pin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pin)
_pin.pin()

from benchmark.items import select_latent_items  # noqa: E402
from benchmark.sanity import run_conversation  # noqa: E402
from benchmark.sweep_fit import aggregate  # noqa: E402
from metering.cache_telemetry import RequestCacheStats, parse_cached_tokens  # noqa: E402
from metering.config import load_engine, load_model, load_sanity_check, require_vram  # noqa: E402
from metering.joule_meter import JouleMeter  # noqa: E402
from metering.ledger import write_run_csv  # noqa: E402
from metering.probe import run_probe  # noqa: E402
from policy.placement import PLACEMENTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LENGTHS = (4, 8, 16, 24, 32, 40)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit prefill joules across tail lengths")
    parser.add_argument("--model", default="qwen2.5-7b-awq")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--results-dir", default="results/jpri/sweep")
    parser.add_argument("--dry-run", action="store_true")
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


def _row(item_id: str, seed: int, repeats: int, placement: str, edit) -> dict:
    return {
        "item_id": item_id,
        "seed": seed,
        "repeats": repeats,
        "placement": placement,
        "prompt_tokens": edit.prompt_tokens,
        "cached_tokens": edit.cached_tokens,
        "created_cache_tokens": edit.created_cache_tokens,
        "e_prefill_j": edit.e_prefill_j,
        "e_prefill_idle_sub_j": edit.e_prefill_idle_sub_j,
        "e_reprefill_invalidation": edit.e_reprefill_invalidation,
        "hit_rate": edit.hit_rate,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_sanity_check()
    model = load_model(args.model)
    engine = load_engine(config.engine)
    base_url = (args.base_url or engine.base_url).rstrip("/")
    origin = base_url[: -len(engine.openai_path)] if base_url.endswith(engine.openai_path) else base_url
    items = select_latent_items(args.n)
    lengths = sorted(set(args.lengths))
    if len(lengths) < 2 or any(length < 1 for length in lengths):
        print("Need at least two positive evidence lengths.", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": model.hf_id,
                    "n": len(items),
                    "seeds": args.seeds,
                    "lengths": lengths,
                    "placements": list(PLACEMENTS),
                    "requests": len(items) * len(args.seeds) * len(lengths) * len(PLACEMENTS) * 2,
                    "paper_figure": False,
                },
                indent=2,
            )
        )
        return 0

    import httpx

    probe = run_probe(idle_s=1.0, interval_s=0.5)
    if not probe.get("ok"):
        print(json.dumps(probe, indent=2), file=sys.stderr)
        return 1
    require_vram(model, float(probe["vram_gb"]))

    chat_url = f"{base_url}/chat/completions"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.results_dir) / model.id / stamp
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ledgers = []
    rows: list[dict] = []
    clock_lock: dict = {"attempted": False}
    with httpx.Client(timeout=180.0) as client:
        _warmup(client, chat_url, model.hf_id, config.warmup_prompts)
        with JouleMeter(poll_s=config.poll_ms / 1000.0, gpu_indices=[args.gpu]) as meter:
            meter.measure_idle(config.idle_baseline_s)
            clock_lock = meter.lock_clocks() if config.lock_clocks else {"attempted": False}
            for seed in args.seeds:
                for index, item in enumerate(items, start=1):
                    for repeats in lengths:
                        for placement in PLACEMENTS:
                            ledger = run_conversation(
                                item,
                                seed=seed,
                                placement=placement,
                                repeats=repeats,
                                request_fn=lambda messages: _chat(client, chat_url, model.hf_id, messages),
                                meter=meter,
                                tokenize_fn=lambda messages: _tokenize(client, origin, model.hf_id, messages),
                            )
                            ledgers.append(ledger)
                            edit = ledger.turns[1]
                            rows.append(_row(str(item["id"]), seed, repeats, placement, edit))
                            print(
                                f"s{seed} {index}/{len(items)} n{repeats:02d} {placement:6} "
                                f"uncached {edit.prompt_tokens - edit.cached_tokens:5} "
                                f"reprefill_j {edit.e_reprefill_invalidation:8.2f}",
                                flush=True,
                            )

    fitted = aggregate(rows)
    summary = {
        "paper_figure": False,
        "human_validated": False,
        "max_tokens": 1,
        "stamp": stamp,
        "model_id": model.id,
        "hf_id": model.hf_id,
        "n": len(items),
        "seeds": args.seeds,
        "lengths": lengths,
        "probe": probe,
        "clock_lock": clock_lock,
        "energy_note": (
            "One-token edits. Fit uses idle-subtracted re-prefill joules on early tails. "
            "Ask price is the mean append edit. A failed clock lock is recorded and the run continues."
        ),
        **fitted,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_run_csv(out_dir / "turns.csv", ledgers)
    print(json.dumps({"fit": summary["fit"], "fit_error": summary["fit_error"], "c_ask_j": summary["c_ask_j"]}, indent=2))
    print(f"wrote {summary_path}")
    return 0 if summary["fit"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
