from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

def detection_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, s)
    return {"auroc": float(roc_auc_score(y, s)), "aupr_out": float(average_precision_score(y, s)),
            "aupr_in": float(average_precision_score(1 - y, -s)),
            "fpr95": float(fpr[np.searchsorted(tpr, 0.95)]), "tpr_fpr5": float(np.interp(0.05, fpr, tpr))}

def decision_metrics(y: np.ndarray, p: np.ndarray, alphas) -> dict:
    y = np.asarray(y).astype(bool)
    return {f"{a:g}": {"fpr": float(np.mean(p[~y] <= a)), "tpr": float(np.mean(p[y] <= a))} for a in alphas}

def dcr_counts(memory, y: np.ndarray) -> list[int] | None:
    if memory is None:
        return None
    n_id = sum(int((y[np.asarray(d, int)] == 0).sum()) for _, d in memory if len(d))
    return [n_id, sum(len(d) for _, d in memory), len(memory)]
