"""Binary and multi-class classification evaluation metrics."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(y_true, y_pred, y_prob=None, num_classes: int = 2):
    """Calculates binary or macro-averaged multi-class classification metrics."""
    avg = "binary" if num_classes == 2 else "macro"
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
    }

    if y_prob is not None:
        try:
            if num_classes == 2:
                prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["AUC-ROC"] = float(roc_auc_score(y_true, prob_pos))
            else:
                metrics["AUC-ROC"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["AUC-ROC"] = float("nan")

    cm = confusion_matrix(y_true, y_pred)
    if num_classes == 2 and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["Specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        metrics["Specificity"] = float("nan")

    return metrics
