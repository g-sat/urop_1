# Cloud GPU validation (Step 2 remainder)

Not run on this Windows laptop: vLLM/SGLang are Linux+CUDA, and `myVenv` is CPU-only torch.

When a Colab/Kaggle GPU session is attached, run in order:

1. `bash scripts/setup_cloud.sh`
2. `python -m metering.probe`
3. Start vLLM with `configs/engines/vllm.yaml` flags (`--enable-prefix-caching --enable-prompt-tokens-details`). If probe VRAM < 24 GB, pass `--model qwen2.5-7b-awq` explicitly; do not auto-switch.
4. `bash scripts/cloud_validate.sh` — second identical prompt must report `cached_tokens > 0`.
5. Compare a 30 s idle window vs a 30 s decode window with `JouleMeter`; joules must separate.

No paper numbers come from that check.
