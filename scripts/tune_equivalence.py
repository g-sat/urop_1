"""Choose an answer-equivalence threshold on AmbigQA train, then score dev once.

Called from the repo root by:
.\\myVenv\\Scripts\\python.exe scripts\\tune_equivalence.py
score_ambigqa_baselines.py freezes cosine at 0.72. This file is the held-out
sweep. No other script builds alias pairs from train qaPairs.

Reads data/ambigqa_train_light.json annotations[].qaPairs[].answer (alias lists).
Reads development batch JSON ambigqa_type and results JSONL fields
id, n, readings, immediate_answers, followup_answers, plus second-pass overrides.
Writes results/ambigqa_cursor/equivalence_tune.json.

User instruction: fix them all one by one and take the help of ECC.
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAUS = [0.50, 0.60, 0.70, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95]
SEED = 0
PAIR_CAP = 1500


def load_decide():
    spec = importlib.util.spec_from_file_location(
        "latent_decide",
        ROOT / "ambiguity_layer" / "latent" / "decide.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answers_of(pair) -> list[str]:
    raw = pair.get("answer") or []
    if isinstance(raw, str):
        raw = [raw]
    return [str(item) for item in raw if str(item).strip()]


def train_pairs(decide) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    data = json.loads((ROOT / "data" / "ambigqa_train_light.json").read_text(encoding="utf-8"))
    positive: list[tuple[str, str]] = []
    negative: list[tuple[str, str]] = []
    rng = random.Random(SEED)
    rows = list(data)
    rng.shuffle(rows)
    for row in rows:
        ann = row["annotations"][0]
        if ann.get("type") != "multipleQAs":
            continue
        groups = [answers_of(pair) for pair in ann.get("qaPairs") or []]
        groups = [group for group in groups if group]
        for group in groups:
            if len(group) < 2:
                continue
            left, right = rng.sample(group, 2)
            if not decide.same_answer(left, right):
                positive.append((left, right))
        if len(groups) >= 2:
            left, right = rng.choice(groups[0]), rng.choice(groups[1])
            if not decide.same_answer(left, right):
                negative.append((left, right))
        if len(positive) >= PAIR_CAP and len(negative) >= PAIR_CAP:
            break
    return positive[:PAIR_CAP], negative[:PAIR_CAP]


def pair_f1(same_pred: np.ndarray, gold_same: np.ndarray) -> float:
    tp = int(np.sum(same_pred & gold_same))
    fp = int(np.sum(same_pred & ~gold_same))
    fn = int(np.sum(~same_pred & gold_same))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def policy_scores(gold: list[bool], pred: list[bool]) -> dict[str, float]:
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    tn = sum((not g) and (not p) for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = tp + fp + fn + tn
    return {
        "accuracy": round((tp + tn) / n, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def load_dev(decide) -> list[dict]:
    revised = {}
    folder = ROOT / "results" / "ambigqa_second_pass"
    for path in folder.glob("pass_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                revised[str(item["id"])] = item
    items = []
    for src in sorted((ROOT / "data" / "ambigqa_batches").glob("batch_*.json")):
        kinds = {
            str(row["id"]): row["ambigqa_type"]
            for row in json.loads(src.read_text(encoding="utf-8"))
        }
        labeled = ROOT / "results" / "ambigqa_cursor" / (src.stem + ".jsonl")
        for line in labeled.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item = revised.get(str(item["id"]), item)
            label = decide.classify(
                item["readings"],
                item["immediate_answers"],
                item["followup_answers"],
            )["label"]
            items.append(
                {
                    "id": str(item["id"]),
                    "gold_multi": kinds[str(item["id"])] == "multipleQAs",
                    "label": label,
                    "n": int(item["n"]),
                    "answers": [str(a) for a in item["immediate_answers"]],
                    "follow": [str(a) for a in item["followup_answers"]],
                }
            )
    return items


def uniform(answers: list[str], vectors: np.ndarray, tau: float, hybrid: bool, decide) -> bool:
    if len(answers) < 2:
        return True
    for index in range(1, len(answers)):
        string_same = decide.same_answer(answers[0], answers[index])
        cosine_same = float(vectors[0] @ vectors[index]) >= tau
        same = (string_same or cosine_same) if hybrid else cosine_same
        if not same:
            return False
    return True


def main() -> None:
    decide = load_decide()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    positive, negative = train_pairs(decide)
    print("pairs", len(positive), len(negative))
    texts = [side for pair in positive + negative for side in pair]
    encoded = np.asarray(
        model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    )
    sims = np.sum(encoded[0::2] * encoded[1::2], axis=1)
    gold_same = np.array([True] * len(positive) + [False] * len(negative))
    sweep = []
    best_f1 = -1.0
    chosen = TAUS[0]
    for tau in TAUS:
        f1 = pair_f1(sims >= tau, gold_same)
        sweep.append({"tau": tau, "same_answer_f1": round(f1, 4)})
        print("tau", sweep[-1])
        if f1 > best_f1:
            best_f1 = f1
            chosen = tau
    print("chosen", chosen, best_f1)

    items = load_dev(decide)
    flat = [answer if answer else " " for item in items for answer in item["answers"]]
    dev_vectors = np.asarray(
        model.encode(flat, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    )
    gold = [item["gold_multi"] for item in items]
    cosine_ask: list[bool] = []
    hybrid_ask: list[bool] = []
    cursor = 0
    cosine_labels = {"decision": 0, "latent": 0, "none": 0}
    hybrid_labels = {"decision": 0, "latent": 0, "none": 0}
    for item in items:
        width = len(item["answers"])
        block = dev_vectors[cursor : cursor + width]
        cursor += width
        cosine_same = uniform(item["answers"], block, chosen, False, decide)
        hybrid_same = uniform(item["answers"], block, chosen, True, decide)
        cosine_ask.append(item["n"] >= 2 and not cosine_same)
        hybrid_ask.append(item["n"] >= 2 and not hybrid_same)
        for bucket, same in ((cosine_labels, cosine_same), (hybrid_labels, hybrid_same)):
            if item["n"] < 2 or same:
                if item["n"] >= 2 and same and not decide._all_same(item["follow"]):
                    bucket["latent"] += 1
                else:
                    bucket["none"] += 1
            else:
                bucket["decision"] += 1

    latent = [item for item in items if item["label"] == "latent"]
    differ_n = 0
    inv_k = []
    for item in latent:
        committed = item["follow"][0]
        differ_n += int(any(not decide.same_answer(committed, other) for other in item["follow"][1:]))
        inv_k.append(1.0 / max(item["n"], 1))
    report = {
        "train_positive_pairs": len(positive),
        "train_negative_pairs": len(negative),
        "sweep": sweep,
        "chosen_tau": chosen,
        "dev_cosine_ask": policy_scores(gold, cosine_ask),
        "dev_hybrid_ask": policy_scores(gold, hybrid_ask),
        "dev_cosine_labels": cosine_labels,
        "dev_hybrid_labels": hybrid_labels,
        "turn2": {
            "latent_n": len(latent),
            "followup_differs_from_other_reading": differ_n,
            "recorded_reading_matches_its_followup": len(latent),
            "mean_accuracy_if_reading_drawn_uniformly": round(float(np.mean(inv_k)) if inv_k else 0.0, 4),
        },
    }
    out = ROOT / "results" / "ambigqa_cursor" / "equivalence_tune.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
