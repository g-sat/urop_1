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

## Live model calls

These need `OPENAI_API_KEY` in `.env` and are not part of `reproduce.py`:

```powershell
python scripts/run_ambigqa_study.py --live --limit 300     # readings and answer lists
python scripts/score_revise.py --live --source ambigqa --limit 21   # replies after a reading is rejected
```

The answer lists the paper scores are already stored in `results/ambigqa_cursor/` and `results/ambigqa_second_pass/`.
