"""
evaluation/threshold.py
=======================
Validation seti üzerinde per-class optimal eşik araması.
"""

from __future__ import annotations
import numpy as np
from evaluation.metrics import binary_counts, safe_prf


def tune_thresholds(
    y_val: np.ndarray,
    p_val: np.ndarray,
    n_steps: int = 91,
) -> np.ndarray:
    """
    Her sınıf için validation F1'ini maksimize eden eşiği bulur.

    Parameters
    ----------
    y_val   : (N, C) int — gerçek etiketler
    p_val   : (N, C) float — tahmin olasılıkları
    n_steps : grid yoğunluğu (default: 0.05..0.95 arası 91 nokta)

    Returns
    -------
    thresholds : (C,) float32
    """
    grid = np.linspace(0.05, 0.95, n_steps, dtype=np.float32)
    C    = y_val.shape[1]
    best = np.full(C, 0.5, dtype=np.float32)

    for c in range(C):
        yt       = y_val[:, c].astype(np.int32)
        pv       = p_val[:, c]
        best_f1  = -1.0
        for t in grid:
            yp = (pv >= t).astype(np.int32)
            tp, fp, fn, _ = binary_counts(yt, yp)
            _, _, f1 = safe_prf(tp, fp, fn)
            if f1 > best_f1:
                best_f1, best[c] = f1, float(t)

    return best


import numpy as np
from sklearn.metrics import f1_score

def find_optimal_thresholds(y_true, y_prob, num_classes=5):
    """
    Finds the optimal threshold per class maximizing the F1-score.
    Grid search from 0.05 to 0.95 with step 0.05.
    """
    thresholds = np.arange(0.05, 1.00, 0.05)
    optimal_thresh = np.zeros(num_classes)

    for c in range(num_classes):
        best_f1 = -1.0
        best_t = 0.5
        for t in thresholds:
            preds = (y_prob[:, c] >= t).astype(int)
            score = f1_score(y_true[:, c], preds)
            if score > best_f1:
                best_f1 = score
                best_t = t
        optimal_thresh[c] = best_t

    return optimal_thresh
