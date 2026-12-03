"""Run Algorithm 1 on the server and score the follow-up it generates.

Called by the user on Kaggle and by scripts/kaggle_two_models.py. No existing
script calls policy.stopping.choose_action against a live server. Reads a
sweep summary (alpha, beta, c_ask) and latent items. Writes
results/jpri/live/<model>/<UTC>/summary.json and decisions.jsonl.
The belief q is a CLI argument. Follow-up gold is used only to score the reply.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_PIN = Path(__file__).resolve().parent / "pin_src.py"
_spec = importlib.util.spec_from_file_location("pin_src", _PIN)
assert _spec is not None and _spec.loader is not None
_pin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pin)
_pin.pin()

from benchmark.items import select_latent_items  # noqa: E402
from benchmark.live_decision import jpri_from_rows, messages_for_action, plan, score_followup  # noqa: E402
from metering.cache_telemetry import parse_cached_tokens  # noqa: E402
from metering.config import load_engine, load_model, load_sanity_check, require_vram  # noqa: E402
from metering.joule_meter import JouleMeter, PhaseWindow  # noqa: E402
from metering.probe import run_probe  # noqa: E402
from policy.placement import PLACEMENTS, align_readings, evidence_text, invalidated_span_tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live cache-aware stopping with follow-up checks")
    parser.add_argument("--model", default="qwen2.5-7b-awq")
    parser.add_argument("--fit", default=None, help="summary.json from run_length_sweep.py")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--c-ask", type=float, default=None)
    parser.add_argument("--q", type=float, default=0.2)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--results-dir", default="results/jpri/live")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _load_cost(args: argparse.Namespace) -> tuple[float, float, float, str]:
    if args.alpha is not None and args.beta is not None and args.c_ask is not None:
        return args.alpha, args.beta, args.c_ask, "cli"
    if not args.fit:
        raise SystemExit("Pass --fit summary.json from the length sweep, or --alpha --beta --c-ask.")
    body = json.loads(Path(args.fit).read_text(encoding="utf-8"))
    fit = body.get("fit") or {}
    alpha = fit.get("alpha")
    beta = fit.get("beta")
    c_ask = body.get("c_ask_j")
    if alpha is None or beta is None or not c_ask or c_ask <= 0:
        raise SystemExit(
            "The sweep summary has no positive (alpha, beta, c_ask). "
            f"fit_error={body.get('fit_error')!r}. Refusing to invent coefficients."
        )
    return float(alpha), float(beta), float(c_ask), str(args.fit)


def _tokenize(client, origin: str, model: str, messages: list[dict[str, str]]) -> list[int]:
    response = client.post(f"{origin}/tokenize", json={"model": model, "messages": messages})
    response.raise_for_status()
    body = response.json()
    tokens = body.get("tokens") or body.get("token_ids")
    if not isinstance(tokens, list):
        raise RuntimeError("tokenize response has no token list")
    return [int(token) for token in tokens]


def _completion(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not 0.0 <= args.q <= 1.0:
        print("q must lie in [0, 1]", file=sys.stderr)
        return 2
    config = load_sanity_check()
    model = load_model(args.model)
    engine = load_engine(config.engine)
    base_url = (args.base_url or engine.base_url).rstrip("/")
    origin = base_url[: -len(engine.openai_path)] if base_url.endswith(engine.openai_path) else base_url
    items = select_latent_items(args.n)
    if args.dry_run:
        if args.fit or args.alpha is not None:
            alpha, beta, c_ask, source = _load_cost(args)
        else:
            alpha = beta = c_ask = source = None
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": model.hf_id,
                    "n": len(items),
                    "q": args.q,
                    "alpha": alpha,
                    "beta": beta,
                    "c_ask_j": c_ask,
                    "cost_source": source,
                    "paper_figure": False,
                },
                indent=2,
            )
        )
        return 0

    alpha, beta, c_ask, source = _load_cost(args)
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

    rows: list[dict] = []
    clock_lock: dict = {"attempted": False}
    with httpx.Client(timeout=180.0) as client:
        ping = [{"role": "user", "content": "Say the word ping and nothing else."}]
        for _ in range(config.warmup_prompts):
            warmup = client.post(
                chat_url,
                json={"model": model.hf_id, "messages": ping, "max_tokens": 1, "temperature": 0},
            )
            warmup.raise_for_status()
        with JouleMeter(poll_s=config.poll_ms / 1000.0, gpu_indices=[args.gpu]) as meter:
            meter.measure_idle(config.idle_baseline_s)
            clock_lock = meter.lock_clocks() if config.lock_clocks else {"attempted": False}
            for index, item in enumerate(items, start=1):
                reading_a, reading_b = align_readings(str(item["readings"][0]), str(item["readings"][1]))
                evidence = evidence_text(str(item["id"]), args.seed, str(item["question"]))
                spans: dict[str, int] = {}
                for placement in PLACEMENTS:
                    before = _tokenize(
                        client,
                        origin,
                        model.hf_id,
                        messages_for_action(
                            "ANSWER_AND_RECORD",
                            placement=placement,
                            evidence=evidence,
                            followup=str(item["followup"]),
                            reading=reading_a,
                        ),
                    )
                    after = _tokenize(
                        client,
                        origin,
                        model.hf_id,
                        messages_for_action(
                            "ANSWER_AND_RECORD",
                            placement=placement,
                            evidence=evidence,
                            followup=str(item["followup"]),
                            reading=reading_b,
                        ),
                    )
                    spans[placement] = invalidated_span_tokens(before, after)
                decided = plan(
                    args.q,
                    c_ask=c_ask,
                    alpha=alpha,
                    beta=beta,
                    l_tail=float(spans["early"]),
                    l_suffix=float(spans["append"]),
                )
                gold = str(item["followup_answers"][0])
                for placement in PLACEMENTS:
                    action = decided["actions"][placement]
                    messages = messages_for_action(
                        action,
                        placement=placement,
                        evidence=evidence,
                        followup=str(item["followup"]),
                        reading=reading_a,
                    )
                    t0 = meter.now()
                    response = client.post(
                        chat_url,
                        json={
                            "model": model.hf_id,
                            "messages": messages,
                            "max_tokens": args.max_tokens,
                            "temperature": 0,
                        },
                    )
                    t1 = meter.now()
                    response.raise_for_status()
                    payload = response.json()
                    stats = parse_cached_tokens(payload)
                    energy = meter.integrate(PhaseWindow(f"{placement}-{action}", t0, t1))
                    text = _completion(payload)
                    scored = {"exact": False, "contains": False} if action == "ASK" else score_followup(text, gold)
                    row = {
                        "item_id": str(item["id"]),
                        "placement": placement,
                        "action": action,
                        "q": args.q,
                        "l_tail": spans["early"],
                        "l_suffix": spans["append"],
                        "trace": decided["trace"],
                        "completion": text[:500],
                        "gold_followup": gold,
                        "followup_exact": scored["exact"],
                        "followup_contains": scored["contains"],
                        "e_request_j": energy.joules,
                        "e_request_idle_sub_j": energy.joules_idle_subtracted,
                        "prompt_tokens": stats.prompt_tokens,
                        "cached_tokens": stats.cached_tokens,
                        "completion_tokens": stats.completion_tokens,
                    }
                    rows.append(row)
                    print(
                        f"{index}/{len(items)} {placement:6} {action:20} "
                        f"exact {int(scored['exact'])} j {energy.joules:7.2f}",
                        flush=True,
                    )

    summary = {
        "paper_figure": False,
        "human_validated": False,
        "max_tokens": args.max_tokens,
        "stamp": stamp,
        "model_id": model.id,
        "hf_id": model.hf_id,
        "q": args.q,
        "alpha": alpha,
        "beta": beta,
        "c_ask_j": c_ask,
        "cost_source": source,
        "probe": probe,
        "clock_lock": clock_lock,
        "by_placement": {
            placement: {
                "actions": {
                    action: sum(1 for row in rows if row["placement"] == placement and row["action"] == action)
                    for action in ("ASK", "ANSWER_AND_RECORD", "ANSWER")
                }
            }
            for placement in PLACEMENTS
        },
        **jpri_from_rows(rows),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in ("by_placement", "jpri_followup_exact", "n_followup_exact")}, indent=2))
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
