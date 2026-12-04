.PHONY: test phase0 plot-phase0

test:
	python -m pytest tests/ambcache -q

phase0:
	python scripts/run_phase0.py --config configs/phase0_t4_qwen7b_awq.yaml

plot-phase0:
	python scripts/plot_phase0.py --summary $(SUMMARY)
