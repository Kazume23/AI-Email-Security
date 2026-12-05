import math

import numpy as np

from .evaluation import binary_metrics


def wilson(successes, count):
    if count == 0:
        return None
    z = 1.959963984540054
    rate = successes / count
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    margin = (
        z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count**2)) / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def warning_metrics(labels, scores, threshold):
    result = binary_metrics(labels, np.asarray(scores) >= threshold, undefined=None)
    negatives = result["false_positive"] + result["true_negative"]
    positives = result["true_positive"] + result["false_negative"]
    result["fpr_ci95"] = wilson(result["false_positive"], negatives)
    result["recall_ci95"] = wilson(result["true_positive"], positives)
    return result


def constrained_thresholds(labels, scores, recall_floor):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1 or set(labels) != {0, 1}:
        raise ValueError(
            "Threshold selection requires both classes and matching scores"
        )
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be finite and between zero and one")
    if not 0 <= recall_floor <= 1:
        raise ValueError("Invalid recall floor")
    below_one = scores[scores < 1]
    candidates = np.unique(
        np.r_[0.0, below_one, np.nextafter(below_one, 1.0), np.nextafter(1.0, 0.0), 1.0]
    )
    order = np.argsort(scores)
    positions = np.searchsorted(scores[order], candidates, side="left")
    positives = int(labels.sum())
    tp = positives - np.r_[0, np.cumsum(labels[order])][positions]
    fp = len(scores) - positions - tp
    recall = tp / positives
    fpr = fp / (len(scores) - positives)
    f1 = 2 * tp / np.maximum(positives + tp + fp, 1)
    eligible = np.flatnonzero((recall >= recall_floor) & (candidates < 1))
    low_index = eligible[
        np.lexsort((-candidates[eligible], -recall[eligible], fpr[eligible]))[0]
    ]
    upper = np.flatnonzero(candidates > candidates[low_index])
    high_index = upper[np.lexsort((-candidates[upper], -f1[upper]))[0]]
    return {"low": float(candidates[low_index]), "high": float(candidates[high_index])}
