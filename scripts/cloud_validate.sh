#!/usr/bin/env bash
# Run on Colab/Kaggle AFTER setup_cloud.sh and AFTER vLLM is listening.
# 1) two identical prompts must show cached_tokens > 0 on the second
# 2) 30s idle vs 30s decode joules must separate
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python -m metering.probe

python - <<'PY'
import json, os, urllib.request
base = os.environ.get("JPRI_ENGINE_URL", "http://127.0.0.1:8000/v1")
model = os.environ.get("JPRI_MODEL", "Qwen/Qwen2.5-7B-Instruct")
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Say the word ping and nothing else."}],
    "max_tokens": 8,
    "stream": False,
}

def chat():
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())

print("=== prefix-cache hit check ===")
first = chat()
second = chat()
print("first usage:", first.get("usage"))
print("second usage:", second.get("usage"))
u = second.get("usage") or {}
details = u.get("prompt_tokens_details") or {}
cached = details.get("cached_tokens") or u.get("cached_tokens") or 0
if not cached:
    raise SystemExit("FAIL: second request cached_tokens was 0; enable prefix caching and prompt-tokens-details")
print("PASS: cached_tokens=", cached)
PY
