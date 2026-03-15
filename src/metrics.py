from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def compute_metrics_np(preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    y_pred = preds.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, y_pred, average="binary", zero_division=0)
    macro_f1 = f1_score(labels, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(labels, y_pred)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_macro": float(macro_f1),
    }
