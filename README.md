# Ask Only When the Answer Changes

Code and data for the paper *Ask Only When the Answer Changes: Decision Ambiguity and Latent Ambiguity in Question Answering* (Garikapati and Srivastava, SRM University-AP).

A question's readings are labeled from their answers, not from how many readings there are:

- **decision**: the immediate answers differ, so ask.
- **latent**: the immediate answers match and a follow-up answer does not, so answer and record the reading.
- **none**: answer.

## Layout

```
ambiguity_layer/
  config.py          settings read from .env
  llm/client.py      OpenAI-compatible client (used only for live model calls)
  latent/
    decide.py        the label and action (string rule)
    cases.py         the 12 specification cases
    broad_cases.py   the 277 authored items
    measure.py       second-turn, clarification-coverage, and word-count measures
    record.py        reading-record inputs (store, forget, delete, ask-then-rebuild)
    embeddings.py    MiniLM embeddings for the cosine ablation
scripts/             one script per result; scripts/reproduce.py runs them in order
data/                AmbigQA dev and train (light), batch question lists, second-pass prompts
results/             every number in the paper, as JSON / JSONL
paper/               latent_ambiguity.tex, figures/, beamer/ (slides)
tests/               unit tests for the label, the measures, and the reading record
archive/             earlier EcoGate / NLP-interception project and old zips; not used by the paper
```

## Setup

```powershell
python -m venv myVenv
.\myVenv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # only needed for live model calls
```

## Reproduce the paper

```powershell
python scripts/reproduce.py
```

This makes no API calls. It runs the tests, rebuilds every file in `results/` that the paper reads, and redraws the figures in `paper/figures/`. Afterwards `git diff --stat results paper/figures` should show no changed result files.

Compile `paper/latent_ambiguity.tex` with pdfLaTeX (Overleaf works). The slides are `paper/beamer/main.tex`; their figures come from `python paper/beamer/make_slide_figures.py`.

## Phase 0: contamination go/no-go

This check asks whether a clean rebuild of the stored reading beats appending a correction, before any energy sweep. Conditions are C0 (correct reading from the start), C1 (wrong reading, never corrected), C2 (wrong reading, then `d` neutral filler turns, then the correction `k` times), and C3 (a fresh prompt that contains only the correct reading). C4, which marks the wrong reading invalid in place, stays off unless `include_delete_mark` is true.

The authored pool has no `true_reading` and no evidence dialogue. The loader treats the first listed reading as reading A and as the true reading, and it stores the question plus the shared immediate answer as the evidence. The ledger states that reading and the follow-up answer it commits to. A correction appends that same ledger sentence. The follow-up turn tells the model to copy that answer even when its own knowledge disagrees, because a bare instruction still lost to memorized facts on the 7B check. Contains-match is on whole tokens, so a short gold such as `2` does not match `2022`. The go/no-go rule uses contains-match. Exact match is reported as `decision_exact`. A cell is GO only when the rebuild-minus-append gap is at least 5 points and the bootstrap 95% interval excludes zero.

`configs/phase0_separation_t4.yaml` runs 10 items at `k=1`, `d=0`. Use it to check that C0 lands on the true follow-up and C1 lands on the other one before the 50-item grid.

Start vLLM yourself (the example config does not launch it), then:

```powershell
python scripts/run_phase0.py --config configs/phase0_t4_qwen7b_awq.yaml
python scripts/plot_phase0.py --summary results/phase0_contamination/<stamp>/qwen2.5-7b-awq/summary.json
```

Resume a partial run with `--resume results/phase0_contamination/<stamp>`. The server command, including prefix caching, is `ambcache.serve.launch.vllm_command`. `make test` runs the mock-server tests. `make phase0` runs the T4 config.

## Live model calls

These need `OPENAI_API_KEY` in `.env` and are not part of `reproduce.py`:

```powershell
python scripts/run_ambigqa_study.py --live --limit 300     # readings and answer lists
python scripts/score_revise.py --live --source ambigqa --limit 21   # replies after a reading is rejected
```

The answer lists the paper scores are already stored in `results/ambigqa_cursor/` and `results/ambigqa_second_pass/`.
