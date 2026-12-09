"""Helpers for reading and presenting persisted model evaluation results."""
from __future__ import annotations

from .feature_config import METADATA_PATH
from .train_model import load_metadata


def evaluation_summary() -> dict | None:
    """Return a dashboard-friendly evaluation summary, or ``None``."""
    metadata = load_metadata(METADATA_PATH)
    if not metadata:
        return None
    metrics = metadata.get("metrics", {})
    matrix = metadata.get("confusion_matrix", {}).get("matrix", [[0, 0], [0, 0]])
    # matrix rows = actual, columns = predicted
    true_negative = matrix[0][0] if matrix else 0
    false_positive = matrix[0][1] if matrix and len(matrix[0]) > 1 else 0
    false_negative = matrix[1][0] if len(matrix) > 1 else 0
    true_positive = matrix[1][1] if len(matrix) > 1 and len(matrix[1]) > 1 else 0
    return {
        "metadata": metadata,
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1_score": metrics.get("f1_score"),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "feature_importance": metadata.get("feature_importance", []),
        "trained_at": metadata.get("training_timestamp"),
        "dataset_size": metadata.get("dataset_size"),
        "sklearn_version": metadata.get("sklearn_version"),
    }


def confusion_matrix_grid() -> list[list[int]]:
    summary = evaluation_summary()
    if not summary:
        return []
    return [
        [summary["true_negative"], summary["false_positive"]],
        [summary["false_negative"], summary["true_positive"]],
    ]
