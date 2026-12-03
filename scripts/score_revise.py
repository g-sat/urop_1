"""Compare store, a forget prompt, deletion, and ask-then-rebuild.

Called by: python scripts/score_revise.py
            python scripts/score_revise.py --live --limit 20

Reads authored latent items from ambiguity_layer.latent.broad_cases, and the
stored AmbigQA lists when that folder is present. Writes
results/broad/revise_inputs.json. With --live, calls the configured model
and writes results/broad/revise_replies.jsonl. Without --live, no reply is
scored. The input check is whether the rejected reading is still in the prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ambiguity_layer.latent.broad_cases import constructed_cases
from ambiguity_layer.latent.decide import classify
from ambiguity_layer.latent.record import POLICIES, build_prompt, score_reply, usable_latent

OUT = ROOT / "results" / "broad" / "revise_inputs.json"
REPLIES = ROOT / "results" / "broad" / "revise_replies.jsonl"


def load_ambigqa_latent() -> list[dict]:
    batches = ROOT / "data" / "ambigqa_batches"
    labeled = ROOT / "results" / "ambigqa_cursor"
    if not labeled.exists():
        return []
    questions: dict[str, str] = {}
    for src in sorted(batches.glob("batch_*.json")):
        for row in json.loads(src.read_text(encoding="utf-8")):
            questions[str(row["id"])] = row["question"]
    revised: dict[str, dict] = {}
    folder = ROOT / "results" / "ambigqa_second_pass"
    for path in sorted(folder.glob("pass_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                revised[str(item["id"])] = item
    found = []
    for path in sorted(labeled.glob("batch_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item = dict(revised.get(str(item["id"]), item))
            item["id"] = str(item["id"])
            item["question"] = questions.get(item["id"], "")
            label = classify(
                item["readings"],
                item["immediate_answers"],
                item["followup_answers"],
            )["label"]
            if label == "latent":
                found.append(item)
    return found


def rejection_rows(items: list[dict]) -> list[dict]:
    """Second message names a reading other than the one used for the first answer."""
    rows = []
    for item in items:
        if not usable_latent(item):
            continue
        for policy in POLICIES:
            built = build_prompt(item, policy, chosen=1, committed=0)
            built["id"] = item.get("id", "")
            built["source"] = item.get("source", "")
            rows.append(built)
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for policy in POLICIES:
        group = [row for row in rows if row["policy"] == policy]
        n = len(group) or 1
        summary[policy] = {
            "n": len(group),
            "rejected_still_in_prompt": round(
                sum(bool(row["rejected_in_prompt"]) for row in group) / n, 4
            ),
            "chosen_in_prompt": round(
                sum(bool(row["chosen_in_prompt"]) for row in group) / n, 4
            ),
            "mean_clarification_turns": round(
                sum(row["clarification_turns"] for row in group) / n, 4
            ),
        }
    return summary


def live_replies(items: list[dict], limit: int, sink) -> list[dict]:
    """Call the configured model. Append each reply to sink as it arrives.

    Called from main() in this file. No other script collects these four replies.
    """
    import time

    from openai import RateLimitError

    from ambiguity_layer import config
    from ambiguity_layer.llm.client import _record_usage, get_client

    usable = [item for item in items if usable_latent(item)][:limit]
    written = []
    client = get_client()
    for item in usable:
        readings = [str(reading) for reading in item["readings"]]
        follow_answers = [str(answer) for answer in item["followup_answers"]]
        for policy in POLICIES:
            built = build_prompt(item, policy, chosen=1, committed=0)
            try:
                resp = client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=[{"role": "user", "content": built["prompt"]}],
                    temperature=0.0,
                    max_tokens=40,
                )
            except RateLimitError:
                sink.write(json.dumps({"stopped": "rate_limit"}) + "\n")
                sink.flush()
                return written
            _record_usage(resp)
            reply = (resp.choices[0].message.content or "").strip()
            rejected = [reading for index, reading in enumerate(readings) if index != 1]
            rejected_answers = [
                answer for index, answer in enumerate(follow_answers) if index != 1
            ]
            scored = score_reply(
                reply, readings[1], rejected, follow_answers[1], rejected_answers
            )
            row = {
                "id": item.get("id", ""),
                "source": item.get("source", ""),
                "policy": policy,
                "reply": reply,
                **scored,
                "clarification_turns": built["clarification_turns"],
            }
            written.append(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(f"{row['source']} {row['id']} {policy}", flush=True)
            time.sleep(0.4)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--source", choices=("both", "ambigqa", "authored"), default="both")
    args = parser.parse_args()

    authored = []
    for item in constructed_cases():
        if item["gold"] == "latent":
            copied = dict(item)
            copied["source"] = "authored"
            authored.append(copied)
    ambig = []
    for item in load_ambigqa_latent():
        copied = dict(item)
        copied["source"] = "ambigqa"
        ambig.append(copied)

    report = {
        "note": (
            "The second message names reading 1 after the first answer used reading 0. "
            "That sentence is removed before the prompt is sent. "
            "rejected_still_in_prompt is 1 when that first reading is still in the text "
            "sent onward. No model reply is included unless --live was used."
        ),
        "authored": summarize(rejection_rows(authored)),
        "ambigqa": summarize(rejection_rows(ambig)),
        "authored_latent": len(authored),
        "authored_usable": sum(1 for item in authored if usable_latent(item)),
        "ambigqa_latent": len(ambig),
        "ambigqa_usable": sum(1 for item in ambig if usable_latent(item)),
        "live": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.live:
        from ambiguity_layer import config

        # Limit applies inside each source, so a small cap cannot hide AmbigQA
        # behind the longer authored list.
        REPLIES.parent.mkdir(parents=True, exist_ok=True)
        replies = []
        with REPLIES.open("w", encoding="utf-8") as sink:
            if args.source in ("both", "ambigqa"):
                replies.extend(live_replies(ambig, args.limit, sink))
            if args.source in ("both", "authored"):
                replies.extend(live_replies(authored, args.limit, sink))
        report["live"] = True
        report["model"] = config.OPENAI_MODEL
        report["live_n_items"] = len({row["id"] for row in replies})
        live_summary = {}
        for source in ("ambigqa", "authored"):
            live_summary[source] = {}
            for policy in POLICIES:
                group = [row for row in replies if row["policy"] == policy and row["source"] == source]
                n = len(group) or 1
                live_summary[source][policy] = {
                    "n": len(group),
                    "contaminated": round(sum(row["contaminated"] for row in group) / n, 4),
                    "matches_chosen_answer": round(
                        sum(row["matches_chosen_answer"] for row in group) / n, 4
                    ),
                    "matches_rejected_answer": round(
                        sum(row["matches_rejected_answer"] for row in group) / n, 4
                    ),
                    "mean_clarification_turns": round(
                        sum(row["clarification_turns"] for row in group) / n, 4
                    ),
                }
        report["live_replies"] = live_summary
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
