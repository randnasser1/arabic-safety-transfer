"""Classification metrics. Macro-F1 is the headline metric (as in the OSACT shared tasks).

AUROC is reported next to it because zero-shot transfer often ranks examples well but is miscalibrated
in the new language: the default 0.5 threshold then gives a poor F1 even when the model "knows".
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute(y_true, prob, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    out = {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "f1_off": f1_score(y, pred, pos_label=1, zero_division=0),
        "precision_off": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall_off": recall_score(y, pred, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "auroc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
        "pred_pos_rate": float(pred.mean()),
        "true_pos_rate": float(y.mean()),
        "n": int(len(y)),
    }
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


_FAST = {
    "macro_f1": lambda y, p: f1_score(y, (p >= 0.5).astype(int), average="macro", zero_division=0),
    "f1_off": lambda y, p: f1_score(y, (p >= 0.5).astype(int), pos_label=1, zero_division=0),
    "auroc": roc_auc_score,
}


def bootstrap_ci(y_true, prob, metric: str = "macro_f1", n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for one metric on one test set."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    fn = _FAST.get(metric) or (lambda yy, pp: compute(yy, pp)[metric])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
