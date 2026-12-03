"""Serve two T4 checkpoints in sequence and run the sweep, then Algorithm 1.

Called by the user from a Kaggle code cell. No existing script starts vLLM
or runs a second checkpoint. It reads configs/models/<id>.yaml, writes
vLLM logs under results/jpri/upgrade/<model>/vllm.log, and invokes
scripts/run_length_sweep.py then scripts/run_live_policy.py. One model is
loaded at a time. The second checkpoint is Qwen2.5-3B-Instruct (fp16).

    python scripts/kaggle_two_models.py --n 8

Stop any server already bound to port 8000 before starting.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import importlib.util

_PIN = Path(__file__).resolve().parent / "pin_src.py"
_spec = importlib.util.spec_from_file_location("pin_src", _PIN)
assert _spec is not None and _spec.loader is not None
_pin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pin)
_pin.pin()

from metering.config import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ("qwen2.5-7b-awq", "qwen2.5-3b")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep and live policy on two T4 checkpoints")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--q", type=float, default=0.2)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--startup-timeout-s", type=int, default=1200)
    return parser.parse_args(argv)


def _serve_command(hf_id: str, quantization: str | None, port: int) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        hf_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    if quantization:
        command.extend(["--quantization", quantization])
    return command


def _port_open(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_until_ready(port: int, timeout_s: int) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _port_open(port):
            return True
        time.sleep(5)
    return False


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        proc.terminate()
    else:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    try:
        proc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=20)


def _run(script: str, extra: list[str]) -> int:
    command = [sys.executable, str(ROOT / "scripts" / script), *extra]
    print(" ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return int(completed.returncode)


def _latest_summary(model_id: str) -> Path | None:
    folder = ROOT / "results" / "jpri" / "sweep" / model_id
    if not folder.exists():
        return None
    stamps = sorted(path for path in folder.iterdir() if (path / "summary.json").exists())
    if not stamps:
        return None
    return stamps[-1] / "summary.json"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if _port_open(args.port):
        print(f"Port {args.port} is already serving. Stop that process, then rerun.", file=sys.stderr)
        return 1
    failures: list[str] = []
    for model_id in args.models:
        model = load_model(model_id)
        log_path = ROOT / "results" / "jpri" / "upgrade" / model.id / "vllm.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = _serve_command(model.hf_id, model.quantization, args.port)
        print(json.dumps({"starting": model.hf_id, "log": str(log_path)}), flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            if not _wait_until_ready(args.port, args.startup_timeout_s):
                print(f"{model.id} did not open /v1/models. See {log_path}", file=sys.stderr)
                failures.append(model.id)
                continue
            base = f"http://127.0.0.1:{args.port}/v1"
            sweep_code = _run(
                "run_length_sweep.py",
                ["--model", model.id, "--n", str(args.n), "--base-url", base, "--gpu", str(args.gpu)],
            )
            fit = _latest_summary(model.id)
            if sweep_code != 0 or fit is None:
                print(f"sweep exit {sweep_code} for {model.id}; skipping the live policy", file=sys.stderr)
                failures.append(model.id)
                continue
            live_code = _run(
                "run_live_policy.py",
                [
                    "--model",
                    model.id,
                    "--n",
                    str(args.n),
                    "--q",
                    str(args.q),
                    "--fit",
                    str(fit),
                    "--base-url",
                    base,
                    "--gpu",
                    str(args.gpu),
                ],
            )
            if live_code != 0:
                failures.append(model.id)
        finally:
            _stop(proc)
            time.sleep(5)
    if failures:
        print(json.dumps({"failed_models": failures}))
        return 1
    print(json.dumps({"ok": True, "models": args.models}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
