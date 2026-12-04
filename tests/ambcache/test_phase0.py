"""Phase 0 loader, prompts, scores, bootstrap, and a mock-server run.

No earlier test file covers ambcache. The mock server stands in for vLLM.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ambcache.analysis.figures import plot_accuracy_heatmap
from ambcache.analysis.stats import comparison_record, go_decision
from ambcache.data.loader import adapt_authored, load_authored, load_jsonl
from ambcache.data.schema import Item, ModelSpec, Phase0Config
from ambcache.experiments.phase0 import run_phase0
from ambcache.measure.score import score_output
from ambcache.prompts.build import build_messages, condition_names, ledger_text
from ambcache.serve.launch import vllm_command


class _Handler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        system = body["messages"][0]["content"]
        text = "YES" if system.startswith("You score") else "alpha-answer"
        _Handler.calls += 1
        payload = {
            "choices": [{"message": {"content": text}}],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args) -> None:
        return


def _item() -> Item:
    return Item(
        id="item-1",
        evidence_turns=[{"role": "user", "content": "How often?"}, {"role": "assistant", "content": "every 10 years"}],
        question="How often?",
        readings={"A": "England", "B": "Scotland"},
        shared_answer="every 10 years",
        true_reading="A",
        followup="When was the last one?",
        followup_gold={"A": "alpha-answer", "B": "beta-answer"},
        source="authored",
        validated=False,
        annotators=[],
    )


def test_authored_adapter_uses_first_reading_as_true() -> None:
    raw = {
        "id": "latent_001",
        "question": "How often?",
        "readings": ["England", "Scotland"],
        "immediate_answers": ["every 10 years", "every 10 years"],
        "followup": "When?",
        "followup_answers": ["2021", "2022"],
    }
    item = adapt_authored(raw)
    assert item.true_reading == "A"
    assert item.readings["B"] == "Scotland"
    assert item.followup_gold["A"] == "2021"
    assert item.validated is False
    assert item.evidence_turns[1].content == "every 10 years"


def test_authored_pool_loads_two_latent_items() -> None:
    items = load_authored(2)
    assert len(items) == 2
    assert items[0].source == "authored"
    assert items[0].id <= items[1].id


def test_append_prompt_places_fillers_then_k_corrections() -> None:
    fillers = [
        {"role": "user", "content": "filler-user"},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "filler-user-2"},
        {"role": "assistant", "content": "Noted."},
    ]
    messages = build_messages(_item(), "C2_append_k2_d1", fillers)
    contents = [message["content"] for message in messages]
    assert contents[0].startswith("You are a clerk.")
    assert "Scotland" in contents[0]
    assert "beta-answer" in contents[0]
    assert "alpha-answer" not in contents[0]
    assert contents[1] == "How often?"
    assert contents[3] == "filler-user"
    true_ledger = ledger_text("England", "alpha-answer")
    assert sum(1 for text in contents if text == true_ledger) == 2
    assert "When was the last one?" in messages[-1]["content"]
    assert "ledger wins" in messages[-1]["content"]
    rebuild = build_messages(_item(), "C3_rebuild", [])
    oracle = build_messages(_item(), "C0_oracle", [])
    assert rebuild == oracle
    assert "Scotland" not in rebuild[0]["content"]
    assert true_ledger in rebuild[0]["content"]
    stale = build_messages(_item(), "C1_stale", [])
    assert ledger_text("Scotland", "beta-answer") in stale[0]["content"]


def test_scores_separate_true_and_stale() -> None:
    scored = score_output("The stored answer is alpha-answer.", "alpha-answer", "beta-answer")
    assert scored["contains_true"] is True
    assert scored["exact_true"] is False
    assert scored["stale_contains"] is False
    assert score_output("2021", "21", "2021")["contains_true"] is False
    assert score_output("2021", "21", "2021")["stale_contains"] is True


def test_go_requires_five_points_and_a_ci_off_zero() -> None:
    assert go_decision(6.0, True, 5.0) is True
    assert go_decision(4.0, True, 5.0) is False
    assert go_decision(10.0, False, 5.0) is False
    wide = comparison_record([1] * 30, [0] * 30, 200, 0, 5.0)
    assert wide["go"] is True
    assert wide["gap_points"] == 100.0
    tie = comparison_record([1, 0, 1, 0], [1, 0, 1, 0], 50, 1, 5.0)
    assert tie["go"] is False


def test_vllm_command_enables_prefix_cache_and_quantization() -> None:
    command = vllm_command(
        ModelSpec(
            id="qwen",
            hf_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
            base_url="http://127.0.0.1:8000/v1",
            quantization="awq",
        ),
        8000,
    )
    assert "--enable-prefix-caching" in command
    assert "--enable-prompt-tokens-details" in command
    assert command[command.index("--quantization") + 1] == "awq"


def test_phase0_against_mock_server_is_resumable(tmp_path: Path) -> None:
    items = tmp_path / "items.jsonl"
    second = _item().model_copy(update={"id": "item-2"})
    items.write_text(_item().model_dump_json() + "\n" + second.model_dump_json() + "\n", encoding="utf-8")
    fillers = tmp_path / "fillers.jsonl"
    fillers.write_text('{"user": "A blank card is on the desk.", "assistant": "Noted."}\n', encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    _Handler.calls = 0
    config = Phase0Config(
        seed=0,
        items_path=str(items),
        models=[ModelSpec(id="mock", hf_id="mock-model", base_url=f"http://127.0.0.1:{port}/v1")],
        k_grid=[1],
        d_grid=[0],
        fillers_path=str(fillers),
        bootstrap_resamples=40,
        enable_judge=True,
        results_dir=str(tmp_path / "results"),
        record_hardware=False,
        request_timeout_s=10,
    )
    try:
        run_dir = run_phase0(config)
        calls_after_first = _Handler.calls
        run_phase0(config, resume=run_dir)
        assert _Handler.calls == calls_after_first
    finally:
        server.shutdown()
    rows = [
        json.loads(line)
        for line in (run_dir / "mock" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2 * len(condition_names([1], [0], False))
    assert {row["condition"] for row in rows} >= {"C0_oracle", "C1_stale", "C3_rebuild"}
    assert all(row["judge"] == "YES" for row in rows)
    assert all(row["cached_tokens"] == 0 for row in rows)
    summary = json.loads((run_dir / "mock" / "summary.json").read_text(encoding="utf-8"))
    assert summary["decision"] == "NO-GO"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clocks_locked"] is False
    assert load_jsonl(items)[0].id == "item-1"


def test_heatmap_writes_pdf_and_png(tmp_path: Path) -> None:
    summary = {
        "c3_minus_c2": [
            {"k": 1, "d": 0, "contains_accuracy": 0.5},
            {"k": 2, "d": 0, "contains_accuracy": 0.25},
            {"k": 1, "d": 2, "contains_accuracy": 1.0},
            {"k": 2, "d": 2, "contains_accuracy": 0.0},
        ]
    }
    pdf_path = tmp_path / "accuracy_kd.pdf"
    png_path = tmp_path / "accuracy_kd.png"
    plot_accuracy_heatmap(summary, pdf_path, png_path)
    assert pdf_path.stat().st_size > 0
    assert png_path.stat().st_size > 0
