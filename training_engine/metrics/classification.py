"""Classification metrics. Everything is derived from model outputs - nothing is assumed."""
from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[t, p] = number of samples of true class t predicted as p."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets.astype(np.int64), preds.astype(np.int64)), 1)
    return cm


def _per_class(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def summary_from_confusion(cm: np.ndarray) -> dict[str, float]:
    """Accuracy and macro precision/recall/F1 over the classes that have samples."""
    precision, recall, f1, support = _per_class(cm)
    present = support > 0
    total = cm.sum()
    return {
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "precision": float(precision[present].mean()) if present.any() else 0.0,
        "recall": float(recall[present].mean()) if present.any() else 0.0,
        "f1": float(f1[present].mean()) if present.any() else 0.0,
    }


def _thin(x: np.ndarray, y: np.ndarray, n: int = 200) -> tuple[list[float], list[float]]:
    if len(x) > n:
        idx = np.unique(np.linspace(0, len(x) - 1, n).round().astype(int))
        x, y = x[idx], y[idx]
    return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]


def classification_report(probs: np.ndarray, targets: np.ndarray, classes: list[str], max_curves: int = 20) -> dict[str, Any]:
    """Full evaluation: summary, per-class table, confusion matrix, one-vs-rest ROC and PR curves."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    n = len(classes)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(targets, preds, n)
    precision, recall, f1, support = _per_class(cm)
    report: dict[str, Any] = {
        **summary_from_confusion(cm),
        "num_samples": int(len(targets)),
        "classes": classes,
        "per_class": [
            {"class": classes[i], "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])} for i in range(n)
        ],
        "confusion_matrix": cm.tolist(),
        "roc_curves": [],
        "pr_curves": [],
    }
    aucs, aps = [], []
    for i in range(n):
        y = (targets == i).astype(np.int32)
        if y.sum() == 0 or y.sum() == len(y):
            continue  # a curve needs both positives and negatives
        auc = float(roc_auc_score(y, probs[:, i]))
        ap = float(average_precision_score(y, probs[:, i]))
        aucs.append(auc)
        aps.append(ap)
        if len(report["roc_curves"]) < max_curves:
            fpr, tpr, _ = roc_curve(y, probs[:, i])
            fx, fy = _thin(fpr, tpr)
            report["roc_curves"].append({"class": classes[i], "auc": auc, "fpr": fx, "tpr": fy})
            p, r, _ = precision_recall_curve(y, probs[:, i])
            rx, py = _thin(r[::-1], p[::-1])
            report["pr_curves"].append({"class": classes[i], "ap": ap, "recall": rx, "precision": py})
    report["macro_auc"] = float(np.mean(aucs)) if aucs else None
    report["macro_ap"] = float(np.mean(aps)) if aps else None
    return report
