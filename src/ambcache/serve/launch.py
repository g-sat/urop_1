"""Build and optionally start the vLLM command for one model.

Called by scripts/run_phase0.py when launch_server is true. Tests only
inspect vllm_command. The log path receives the server's stdout.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from ambcache.data.schema import ModelSpec


def vllm_command(model: ModelSpec, port: int) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model.hf_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        model.dtype,
        "--max-model-len",
        str(model.max_model_len),
        "--gpu-memory-utilization",
        str(model.gpu_memory_utilization),
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    if model.quantization:
        command.extend(["--quantization", model.quantization])
    return command


def port_of(base_url: str) -> int:
    number = base_url.rstrip("/").split(":")[-1].split("/")[0]
    return int(number)


def wait_until_ready(base_url: str, timeout_s: float) -> bool:
    origin = base_url.rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[: -len("/v1")]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{origin}/v1/models", timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2)
    return False


def start_server(model: ModelSpec, log_path: str) -> subprocess.Popen:
    command = vllm_command(model, port_of(model.base_url))
    log = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def stop_server(proc: subprocess.Popen) -> None:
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
