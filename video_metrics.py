"""
video_metrics.py

Reusable, dependency-light metric helpers for turning frame-level URDMU
predictions into video-level detection metrics.

Nothing in here touches the network or the data loader — it only operates on
numpy arrays that ucf_video_eval.py hands it. That keeps it testable and
reusable if you ever add a second dataset.
"""
import re
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve

UCF_CATEGORIES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "RoadAccidents", "Robbery", "Shooting", "Shoplifting",
    "Stealing", "Vandalism", "Normal",
]


def video_category(name: str) -> str:
    """'Abuse028_x264' -> 'Abuse', 'Normal_Videos123_x264' -> 'Normal'."""
    if "Normal" in name:
        return "Normal"
    m = re.match(r"^[A-Za-z]+", name)
    return m.group() if m else name

def frame_level_auc(frame_gt: np.ndarray, frame_predict: np.ndarray):
    fpr, tpr, thresholds = roc_curve(frame_gt, frame_predict)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(frame_gt, frame_predict)
    pr_auc = auc(recall, precision)
    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "fpr": fpr, "tpr": tpr, "roc_thresholds": thresholds,
    }


def youden_threshold(fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray):
    """Return (best_threshold, J) maximizing Youden's J = TPR - FPR."""
    j = tpr - fpr
    idx = int(np.argmax(j))
    thr = thresholds[idx]
    # roc_curve's first threshold is often +inf (the "reject everything"
    # point); guard against picking that degenerate point.
    if not np.isfinite(thr):
        finite_idx = np.where(np.isfinite(thresholds))[0]
        idx = finite_idx[np.argmax(j[finite_idx])]
        thr = thresholds[idx]
    return float(thr), float(j[idx])


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    c = confusion_counts(y_true, y_pred)
    tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {**c, "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1}


def per_category_fn(names, categories, y_true, y_pred):
    """
    Per-anomaly-category false-negative breakdown.
    names/categories/y_true/y_pred are parallel arrays (one entry per video).
    Only anomaly categories (y_true == 1) are reported — FN is undefined
    for Normal videos.
    """
    out = {}
    names = list(names)
    categories = np.asarray(categories)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    for cat in sorted(set(categories)):
        if cat == "Normal":
            continue
        mask = (categories == cat) & (y_true == 1)
        total = int(mask.sum())
        if total == 0:
            continue
        fn = int(np.sum(mask & (y_pred == 0)))
        out[cat] = {
            "total_anomalous_videos": total,
            "FN": fn,
            "FN_rate": fn / total,
        }
    return out


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "best": float(np.max(arr)), "n": int(len(arr))}
