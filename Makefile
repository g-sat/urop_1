.PHONY: test phase0 plot-phase0 regions validate-sheet agreement identify-prefill

test:
	python -m pytest tests/ambcache -q

phase0:
	python scripts/run_phase0.py --config configs/phase0_t4_qwen7b_awq.yaml

plot-phase0:
	python scripts/plot_phase0.py --summary $(SUMMARY)

regions:
	python scripts/plot_regions.py --config configs/decision_scenario.yaml

validate-sheet:
	python scripts/prepare_validation.py

agreement:
	python scripts/score_agreement.py --sheet data/ambcache/annotation_sheet.jsonl

identify-prefill:
	python scripts/identify_prefill.py --summary $(SUMMARY)
