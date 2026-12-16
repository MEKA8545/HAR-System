"""Shared multiclass metrics. Pass integer ground truth and predicted probabilities."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from training.data import NUM_CLASSES, CONFIG

def evaluate(y_true, probabilities, split="test"):
    y_true = np.asarray(y_true)
    p = np.asarray(probabilities)
    if y_true.ndim != 1 or not np.issubdtype(y_true.dtype, np.integer) or np.any((y_true < 0) | (y_true >= NUM_CLASSES)):
        raise ValueError("Expected integer true labels 0..5")
    if p.shape != (len(y_true), NUM_CLASSES) or len(y_true) == 0 or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Expected nonempty normalized probabilities of shape (N, 6)")
    pred = p.argmax(axis=1)
    ids = list(range(NUM_CLASSES))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, labels=ids, average="macro", zero_division=0)
    return {"split": split, "n_samples": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision_macro": float(precision), "recall_macro": float(recall), "f1_macro": float(f1),
            "confusion_matrix": confusion_matrix(y_true, pred, labels=ids).tolist(),
            "per_class": classification_report(y_true, pred, labels=ids, target_names=CONFIG["labels"], output_dict=True, zero_division=0)}

def save_metrics(metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
