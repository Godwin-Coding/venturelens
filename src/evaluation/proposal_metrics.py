"""Evaluation metrics promised by the VentureLens proposal.

These functions provide the reproducible harness. Results must only be published after
real hand-labelled decks/questions are supplied; the project does not fabricate labels.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def field_level_accuracy(predicted: list[dict], expected: list[dict]) -> dict[str, float]:
    if len(predicted) != len(expected):
        raise ValueError("Predicted and expected case counts must match")
    correct = total = 0
    for prediction, truth in zip(predicted, expected):
        for field, expected_value in truth.items():
            total += 1
            value = prediction.get(field)
            if isinstance(value, dict):
                value = value.get("value")
            correct += int(value == expected_value)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0.0}


def retrieval_recall_at_k(
    questions: list[dict], search: Callable[[str, int], list], k: int = 5,
) -> float:
    if not questions:
        return 0.0
    hits = 0
    for item in questions:
        results = search(item["question"], k)
        returned = {result.chunk.source for result in results}
        hits += int(bool(returned.intersection(set(item["relevant_sources"]))))
    return hits / len(questions)


def citation_correctness(memo_rows: list[dict], allowed_sources: set[str]) -> float:
    cited = [row.get("Citation") for row in memo_rows if row.get("Citation") != "NIL"]
    if not cited:
        return 0.0
    return sum(citation in allowed_sources for citation in cited) / len(cited)


def sizing_backtest(recommended_amounts, outcomes) -> dict[str, float]:
    """Compare outcome hit rate of recommended dollars with equal weighting."""
    weights = np.asarray(recommended_amounts, dtype=float)
    labels = np.asarray(outcomes, dtype=float)
    if weights.shape != labels.shape or weights.ndim != 1:
        raise ValueError("Recommendations and outcomes must be equal-length vectors")
    if np.any(weights < 0) or np.any((labels < 0) | (labels > 1)):
        raise ValueError("Recommendations must be non-negative and outcomes binary")
    allocated_hit_rate = float(np.dot(weights, labels) / weights.sum()) if weights.sum() else 0.0
    equal_weight_hit_rate = float(labels.mean()) if len(labels) else 0.0
    return {
        "allocated_hit_rate": allocated_hit_rate,
        "equal_weight_hit_rate": equal_weight_hit_rate,
        "lift": allocated_hit_rate / equal_weight_hit_rate if equal_weight_hit_rate else 0.0,
    }
