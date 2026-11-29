"""Equal error rate for scores oriented towards bona fide speech."""
import numpy as np
from sklearn.metrics import roc_curve


def eer(scores, labels):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if scores.size != labels.size or not np.isfinite(scores).all():
        raise ValueError("Scores and labels must be finite and equally sized.")
    mapping = {"bonafide": 1, "spoof": 0, "1": 1, "0": 0}
    try:
        y = np.array([mapping[str(x).lower()] for x in labels])
    except KeyError as exc:
        raise ValueError("Expected bonafide/spoof or 1/0 labels.") from exc
    if np.unique(y).size != 2:
        raise ValueError("Both bona fide and spoof samples are required.")
    fpr, tpr, thresholds = roc_curve(y, scores, pos_label=1, drop_intermediate=False)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2), float(thresholds[idx])
