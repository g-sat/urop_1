"""Measure re-prefill joules at requested tail lengths.

The user runs this against a vLLM server that already has prefix caching
and prompt-token details on. Each kept point is an edit at the front of a
prompt whose uncached length matches the requested tail. Points that miss
that check are logged and dropped. The fit is attempted only on kept points.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

_PIN = Path(__file__).resolve().parent / "pin_src.py"
_spec = importlib.util.spec_from_file_location("pin_src", _PIN)
assert _spec is not None and _spec.loader is not None
_pin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pin)
_pin.pin()

from ambcache.measure.tail import accept_uncached, fit_filler, length_band, messages  # noqa: E402
from metering.cache_telemetry import parse_cached_tokens  # noqa: E402
from metering.config import load_engine, load_model, load_sanity_check, require_vram  # noqa: E402
from metering.joule_meter import JouleMeter, PhaseWindow, energy_record  # noqa: E402
from metering.probe import run_probe  # noqa: E402
from scripts.identify_prefill import identify  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEDGER_A = "reading alpha one"
LEDGER_B = "reading beta two"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled-tail re-prefill sweep")
    parser.add_argument("--model", default="qwen2.5-7b-awq")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--results-dir", default="results/jpri/controlled_tail")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def session_privilege() -> dict[str, object]:
    """Record whether this process can lock GPU clocks. A denial is a valid state."""
    report: dict[str, object] = {"uid": None, "sudo_passwordless": False}
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        report["uid"] = getuid()
    try:
        proc = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True, timeout=5, check=False)
        report["sudo_passwordless"] = proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        report["sudo_passwordless"] = False
    return report


def _eligible(lengths: list[int], max_model_len: int) -> tuple[list[int], list[dict[str, str]]]:
    kept: list[int] = []
    skipped: list[dict[str, str]] = []
    for length in sorted(set(lengths)):
        if length + 32 > max_model_len:
            skipped.append({"length": str(length), "reason": f"exceeds max_model_len {max_model_len}"})
        else:
            kept.append(length)
    return kept, skipped


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.repeats < 1:
        print("repeats must be positive", file=sys.stderr)
        return 2
    config = load_sanity_check()
    model = load_model(args.model)
    engine = load_engine(config.engine)
    lengths, skipped = _eligible(args.lengths, model.max_model_len)
    if args.dry_run:
        print(json.dumps({"lengths": lengths, "skipped": skipped, "repeats": args.repeats, "paper_figure": False}, indent=2))
        return 0 if len(lengths) >= 3 else 2
    if len(lengths) < 3:
        print(json.dumps({"skipped": skipped, "error": "fewer than three lengths fit the context"}), file=sys.stderr)
        return 2

    base_url = (args.base_url or engine.base_url).rstrip("/")
    origin = base_url[: -len(engine.openai_path)] if base_url.endswith(engine.openai_path) else base_url
    probe = run_probe(idle_s=1.0, interval_s=0.5)
    if not probe.get("ok"):
        print(json.dumps(probe, indent=2), file=sys.stderr)
        return 1
    require_vram(model, float(probe["vram_gb"]))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.results_dir) / model.id / stamp
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    chat_url = f"{base_url}/chat/completions"
    order = [(length, repeat) for length in lengths for repeat in range(args.repeats)]
    random.Random(args.seed).shuffle(order)
    rows: list[dict] = []
    dropped: list[dict] = []

    def tokenize(payload: list[dict[str, str]]) -> int:
        response = client.post(f"{origin}/tokenize", json={"model": model.hf_id, "messages": payload})
        response.raise_for_status()
        body = response.json()
        tokens = body.get("tokens") or body.get("token_ids") or []
        return len(tokens)

    def chat(payload: list[dict[str, str]], meter: JouleMeter):
        t0 = meter.now()
        response = client.post(
            chat_url,
            json={"model": model.hf_id, "messages": payload, "max_tokens": 1, "temperature": 0},
        )
        response.raise_for_status()
        stats = parse_cached_tokens(response.json())
        energy = meter.integrate(PhaseWindow("edit", t0, meter.now()))
        return stats, energy

    with httpx.Client(timeout=180.0) as client:
        for _ in range(args.warmup):
            client.post(
                chat_url,
                json={
                    "model": model.hf_id,
                    "messages": [{"role": "user", "content": "Say ping."}],
                    "max_tokens": 1,
                    "temperature": 0,
                },
            ).raise_for_status()
        with JouleMeter(poll_s=config.poll_ms / 1000.0, gpu_indices=[args.gpu]) as meter:
            idle_before_w = meter.measure_idle(config.idle_baseline_s)
            clock_lock = meter.lock_clocks() if config.lock_clocks else {"attempted": False, "succeeded": False}
            if config.strict_clock_lock and not clock_lock.get("succeeded"):
                print(json.dumps({"clocks_locked": False, "clock_lock": clock_lock}, indent=2), file=sys.stderr)
                return 2
            for index, (length, repeat) in enumerate(order, start=1):
                nonce = f"L{length}-r{repeat}-s{args.seed}"
                filler = fit_filler(tokenize, LEDGER_A, nonce, length)
                primed = messages(LEDGER_A, filler, nonce)
                edited = messages(LEDGER_B, filler, nonce)
                chat(primed, meter)
                stats, energy = chat(edited, meter)
                uncached = int(stats.prompt_tokens or 0) - int(stats.cached_tokens or 0)
                ok, reason = accept_uncached(length, uncached)
                row = {
                    "length_target": length,
                    "repeat": repeat,
                    "uncached": uncached,
                    "prompt_tokens": stats.prompt_tokens,
                    "cached_tokens": stats.cached_tokens,
                    "kept": ok,
                    "reason": reason,
                    **energy_record(energy),
                }
                print(
                    f"{index}/{len(order)} L{length} r{repeat} uncached {uncached} "
                    f"kept {ok} j {energy.joules_idle_subtracted:.2f}",
                    flush=True,
                )
                if ok:
                    rows.append(row)
                else:
                    dropped.append(row)
            idle_after_w = meter.measure_idle(config.idle_baseline_s)

    by_length: dict[int, list[float]] = {}
    for row in rows:
        by_length.setdefault(int(row["length_target"]), []).append(float(row["joules_idle_sub"]))
    fit_lengths = [float(length) for length in sorted(by_length)]
    fit_joules = [sum(by_length[int(length)]) / len(by_length[int(length)]) for length in fit_lengths]
    fitted = identify(fit_lengths, fit_joules) if len(set(fit_lengths)) >= 3 else {
        "slope_identified": False,
        "fit_error": "fewer than three kept lengths",
    }
    bands = {
        str(length): length_band(values)
        for length, values in sorted(by_length.items())
    }
    summary = {
        "paper_figure": False,
        "human_validated": False,
        "strict_clock_lock": config.strict_clock_lock,
        "clocks_locked": bool(clock_lock.get("succeeded")),
        "clock_lock": clock_lock,
        "privilege": session_privilege(),
        "idle_power_before_w": idle_before_w,
        "idle_power_after_w": idle_after_w,
        "probe": probe,
        "skipped_lengths": skipped,
        "n_kept": len(rows),
        "n_dropped": len(dropped),
        "by_length": bands,
        "kept": rows,
        "dropped": dropped,
        "fit": fitted,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "clocks_locked": summary["clocks_locked"],
        "strict_clock_lock": summary["strict_clock_lock"],
        "idle_power_before_w": idle_before_w,
        "idle_power_after_w": idle_after_w,
        "by_length": bands,
        "n_kept": len(rows),
        "n_dropped": len(dropped),
        "path": str(path),
    }, indent=2))
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
