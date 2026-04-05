"""
Evaluation metrics for transplant AI models.
Covers both rejection classification and clonotype expansion detection.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive binary classification metrics.
    Primary metric for clinical use: sensitivity at 95% specificity.

    Parameters
    ----------
    y_true : array of 0/1 labels
    y_prob : array of predicted probabilities [0, 1]
    threshold : operating threshold for binary predictions
    """
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": recall_score(1 - y_true, 1 - y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "n_total": len(y_true),
    }

    # AUROC (requires both classes present)
    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = roc_auc_score(y_true, y_prob)
        metrics["sensitivity_at_95spec"] = _sensitivity_at_specificity(y_true, y_prob, 0.95)
        metrics["sensitivity_at_90spec"] = _sensitivity_at_specificity(y_true, y_prob, 0.90)
    else:
        metrics["auroc"] = float("nan")
        metrics["sensitivity_at_95spec"] = float("nan")
        metrics["sensitivity_at_90spec"] = float("nan")

    # AUPRC
    if len(np.unique(y_true)) > 1:
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
        metrics["auprc"] = auc(rec_curve, prec_curve)
    else:
        metrics["auprc"] = float("nan")

    return metrics


def multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict:
    """
    Compute multiclass classification metrics.
    Used for Banff class prediction and treatment response.
    """
    labels = list(range(len(class_names)))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=labels),
    }

    # Per-class metrics
    report = classification_report(
        y_true, y_pred, target_names=class_names, labels=labels,
        output_dict=True, zero_division=0,
    )
    metrics["per_class"] = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
            "support": report[name]["support"],
        }
        for name in class_names if name in report
    }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    return metrics


def calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """
    Compute calibration metrics (predicted probability vs observed frequency).
    Essential for clinical confidence scores.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = []
    bin_true_freq = []
    bin_pred_mean = []
    bin_counts = []

    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
        bin_true_freq.append(y_true[mask].mean())
        bin_pred_mean.append(y_prob[mask].mean())
        bin_counts.append(int(mask.sum()))

    # Expected Calibration Error
    ece = 0.0
    total = len(y_prob)
    for freq, pred, count in zip(bin_true_freq, bin_pred_mean, bin_counts):
        ece += (count / total) * abs(freq - pred)

    return {
        "ece": ece,
        "bin_centers": bin_centers,
        "bin_true_freq": bin_true_freq,
        "bin_pred_mean": bin_pred_mean,
        "bin_counts": bin_counts,
    }


def expansion_detection_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Metrics specific to clonotype expansion detection.
    Optimized for sensitivity (missing an expanded clone is the critical failure).
    """
    metrics = binary_classification_metrics(y_true, y_scores, threshold)

    # PPV at operating threshold
    y_pred = (y_scores >= threshold).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    metrics["ppv_at_threshold"] = tp / max(tp + fp, 1)

    # Find threshold for 90% sensitivity
    metrics["threshold_for_90sens"] = _threshold_for_sensitivity(y_true, y_scores, 0.90)

    return metrics


def _sensitivity_at_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_specificity: float,
) -> float:
    """Find sensitivity at a given specificity level."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificities = 1 - fpr

    # Find the threshold closest to target specificity
    valid = specificities >= target_specificity
    if not valid.any():
        return 0.0
    idx = np.where(valid)[0][-1]
    return float(tpr[idx])


def _threshold_for_sensitivity(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_sensitivity: float,
) -> float:
    """Find the lowest threshold that achieves target sensitivity."""
    thresholds = np.linspace(0, 1, 100)
    for t in thresholds:
        preds = (y_scores >= t).astype(int)
        sens = recall_score(y_true, preds, zero_division=0)
        if sens >= target_sensitivity:
            return float(t)
    return 0.0
