"""Explicit multiclass classifier metrics; no inference about training variation."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score


def multiclass_metrics(labels, probabilities, classes):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    k = len(classes)
    if probabilities.shape != (len(labels), k) or not np.array_equal(np.unique(labels), np.arange(k)):
        raise ValueError('Every declared class and an aligned probability column are required')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('Probabilities must be finite and nonnegative')
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0)
    prediction = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = prediction == labels
    ece, bins = 0., []
    for i in range(10):
        selected = (confidence >= i / 10) & ((confidence < (i + 1) / 10) if i < 9 else (confidence <= 1))
        n = int(selected.sum())
        accuracy = float(correct[selected].mean()) if n else None
        average_confidence = float(confidence[selected].mean()) if n else None
        if n:
            ece += selected.mean() * abs(average_confidence - accuracy)
        bins.append({'lower': i / 10, 'upper': (i + 1) / 10, 'count': n,
                     'accuracy': accuracy, 'mean_confidence': average_confidence})
    auc = {name: float(roc_auc_score(labels == i, probabilities[:, i])) for i, name in enumerate(classes)}
    return {'class_order': list(classes), 'class_counts': np.bincount(labels, minlength=k).tolist(),
            'balanced_accuracy': float(balanced_accuracy_score(labels, prediction)),
            'accuracy': float(correct.mean()), 'macro_f1': float(f1_score(labels, prediction, average='macro', zero_division=0)),
            'auc_ovr_per_class': auc, 'auc_ovr_macro': float(np.mean(list(auc.values()))),
            'confusion_matrix_rows_true_columns_predicted': confusion_matrix(labels, prediction, labels=np.arange(k)).tolist(),
            'cross_entropy_nats': float(log_loss(labels, probabilities, labels=np.arange(k))),
            'brier_multiclass_sum': float(np.square(probabilities - np.eye(k)[labels]).sum(1).mean()),
            'ece_10_equal_width_bins': float(ece), 'calibration_bins': bins}
