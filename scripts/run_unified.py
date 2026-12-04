"""Execute ask, record, and keep-and-correct on the same items.

Each action is a real request. The follow-up is scored in that same trial,
and the joules are the idle-subtracted energy of the trial. Algorithm 1
then chooses ASK or ANSWER_AND_RECORD from those two mean joule costs.
The server is already running. clocks_locked false is a recorded state.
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

from ambcache.data.loader import load_authored  # noqa: E402
from ambcache.experiments.unified import action_summary, algorithm1_action  # noqa: E402
from ambcache.measure.score import score_output  # noqa: E402
from ambcache.prompts.unified import (  # noqa: E402
    ask_followup_messages,
    ask_messages,
    keep_messages,
    record_messages,
)
from metering.config import load_engine, load_model, load_sanity_check, require_vram  # noqa: E402
from metering.joule_meter import JouleMeter, PhaseWindow  # noqa: E402
from metering.probe import run_probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("ASK", "ANSWER_AND_RECORD", "KEEP_AND_CORRECT")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified action, energy, and follow-up run")
    parser.add_argument("--model", default="qwen2.5-7b-awq")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--results-dir", default="results/jpri/unified")
    return parser.parse_args(argv)


def _privilege() -> dict[str, object]:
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


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.limit < 1:
        print("limit must be positive", file=sys.stderr)
        return 2
    config = load_sanity_check()
    model = load_model(args.model)
    engine = load_engine(config.engine)
    items = load_authored(50)[: args.limit]
    probe = run_probe(idle_s=1.0, interval_s=0.5)
    if not probe.get("ok"):
        print(json.dumps(probe, indent=2), file=sys.stderr)
        return 1
    require_vram(model, float(probe["vram_gb"]))
    base_url = (args.base_url or engine.base_url).rstrip("/")
    chat_url = f"{base_url}/chat/completions"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / args.results_dir / model.id / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    order = list(items)
    rng.shuffle(order)
    rows: list[dict] = []

    def complete(client: httpx.Client, meter: JouleMeter, messages: list[dict[str, str]], max_tokens: int):
        t0 = meter.now()
        response = client.post(
            chat_url,
            json={"model": model.hf_id, "messages": messages, "max_tokens": max_tokens, "temperature": 0},
        )
        response.raise_for_status()
        body = response.json()
        energy = meter.integrate(PhaseWindow("trial", t0, meter.now()))
        text = body["choices"][0]["message"]["content"]
        return text, energy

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
                print(json.dumps({"clocks_locked": False, "clock_lock": clock_lock}), file=sys.stderr)
                return 2
            done = 0
            total = len(order) * len(ACTIONS)
            for item in order:
                actions = list(ACTIONS)
                rng.shuffle(actions)
                for action in actions:
                    done += 1
                    if action == "ASK":
                        question, ask_energy = complete(client, meter, ask_messages(item), 32)
                        output, follow_energy = complete(client, meter, ask_followup_messages(item, question), 32)
                        joules = ask_energy.joules_idle_subtracted + follow_energy.joules_idle_subtracted
                        gross = ask_energy.joules + follow_energy.joules
                        duration = ask_energy.duration_s + follow_energy.duration_s
                    elif action == "ANSWER_AND_RECORD":
                        output, energy = complete(client, meter, record_messages(item), 32)
                        joules = energy.joules_idle_subtracted
                        gross = energy.joules
                        duration = energy.duration_s
                    else:
                        output, energy = complete(client, meter, keep_messages(item), 32)
                        joules = energy.joules_idle_subtracted
                        gross = energy.joules
                        duration = energy.duration_s
                    scored = score_output(
                        output,
                        item.followup_gold[item.true_reading],
                        item.followup_gold[item.wrong_reading()],
                    )
                    rows.append({
                        "item_id": item.id,
                        "action": action,
                        "output": output,
                        "joules": gross,
                        "joules_idle_sub": joules,
                        "duration_s": duration,
                        "contains_true": scored["contains_true"],
                        "stale_contains": scored["stale_contains"],
                    })
                    print(
                        f"{done}/{total} {item.id} {action} correct {scored['contains_true']} j {joules:.2f}",
                        flush=True,
                    )
            idle_after_w = meter.measure_idle(config.idle_baseline_s)

    summary_actions = action_summary(rows)
    ask_j = float(summary_actions.get("ASK", {}).get("mean_j", 0.0))
    record_j = float(summary_actions.get("ANSWER_AND_RECORD", {}).get("mean_j", 0.0))
    decision = algorithm1_action(ask_j, record_j, q=1.0)
    chosen = str(decision["action"])
    summary = {
        "paper_figure": False,
        "human_validated": False,
        "strict_clock_lock": config.strict_clock_lock,
        "clocks_locked": bool(clock_lock.get("succeeded")),
        "clock_lock": clock_lock,
        "privilege": _privilege(),
        "idle_power_before_w": idle_before_w,
        "idle_power_after_w": idle_after_w,
        "probe": probe,
        "q": 1.0,
        "q_note": "The stored reading is the wrong one, so a rejected commitment is certain.",
        "max_tokens": 32,
        "n_items": len(order),
        "actions": summary_actions,
        "algorithm1": decision,
        "chosen_accuracy": summary_actions.get(chosen, {}).get("accuracy"),
        "chosen_mean_j": summary_actions.get(chosen, {}).get("mean_j"),
        "rows": rows,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "actions": summary_actions,
        "algorithm1": decision,
        "chosen_accuracy": summary["chosen_accuracy"],
        "chosen_mean_j": summary["chosen_mean_j"],
        "clocks_locked": summary["clocks_locked"],
        "path": str(path),
    }, indent=2))
    return 0 if len(rows) == len(order) * len(ACTIONS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
