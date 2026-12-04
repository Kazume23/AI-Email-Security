import numpy as np


FALSE_ALARM_COST = 1
MISSED_ATTACK_COST = 4


def ratio(numerator, denominator, undefined=None):
    return numerator / denominator if denominator else undefined


def binary_metrics(labels, predicted, undefined=0.0):
    labels = np.asarray(labels)
    predicted = np.asarray(predicted, dtype=bool)
    if (
        labels.shape != predicted.shape
        or labels.ndim != 1
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Invalid binary classification inputs")
    positive = labels == 1
    tp = int(np.count_nonzero(positive & predicted))
    fp = int(np.count_nonzero(~positive & predicted))
    fn = int(np.count_nonzero(positive & ~predicted))
    tn = len(labels) - tp - fp - fn
    return {
        "precision": ratio(tp, tp + fp, undefined),
        "recall": ratio(tp, tp + fn, undefined),
        "f1": ratio(2 * tp, 2 * tp + fp + fn, undefined),
        "fpr": ratio(fp, fp + tn, undefined),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def warning_quality(report):
    metrics = report["warnings"]
    false_alarm_cost, missed_attack_cost = FALSE_ALARM_COST, MISSED_ATTACK_COST
    false_positive, false_negative = (
        metrics["false_positive"],
        metrics["false_negative"],
    )
    negatives = false_positive + metrics["true_negative"]
    positives = false_negative + metrics["true_positive"]
    loss = false_alarm_cost * false_positive + missed_attack_cost * false_negative
    trivial = min(false_alarm_cost * negatives, missed_attack_cost * positives)
    return {
        "false_alarm_cost": false_alarm_cost,
        "missed_attack_cost": missed_attack_cost,
        "loss": loss,
        "best_trivial_loss": trivial,
        "passes": bool(
            report["coverage"] == 1 and positives and negatives and loss < trivial
        ),
    }


def choose_thresholds(labels, scores, steps):
    candidates = np.linspace(0.001, 0.999, steps)
    predictions = np.asarray(scores)[:, None] >= candidates[None, :]
    positive = np.asarray(labels, dtype=bool)[:, None]
    tp = (predictions & positive).sum(axis=0)
    fp = (predictions & ~positive).sum(axis=0)
    fn = (~predictions & positive).sum(axis=0)
    f2 = 5 * tp / np.maximum(5 * tp + 4 * fn + fp, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fn + fp, 1)
    low_index = int(np.argmax(f2))
    low_index = min(low_index, len(candidates) - 2)
    high_index = low_index + 1 + int(np.argmax(f1[low_index + 1 :]))
    return {"low": float(candidates[low_index]), "high": float(candidates[high_index])}


def evaluate_scores(labels, scores, thresholds):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (
        labels.shape != scores.shape
        or labels.ndim != 1
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Invalid scores or labels")
    count = len(scores)
    valid = np.isfinite(scores) & (scores >= 0) & (scores <= 1)
    labels, scores = labels[valid], scores[valid]
    warning = scores >= thresholds["low"]
    danger = scores >= thresholds["high"]
    return {
        "count": count,
        "warnings": binary_metrics(labels, warning, undefined=None),
        "strong_alerts": binary_metrics(labels, danger, undefined=None),
        "suspicious_fraction": ratio(
            int(np.count_nonzero(warning & ~danger)), len(scores)
        ),
        "analysis_errors": count - len(scores),
        "coverage": ratio(len(scores), count),
    }


def classify_score(score, thresholds):
    if score < thresholds["low"]:
        return "safe", "low"
    if score < thresholds["high"]:
        return "suspicious", "medium"
    return "dangerous", "high"


def text_classifier_analysis(score, thresholds, model_name):
    verdict, risk = classify_score(score, thresholds)
    recommendations = {
        "safe": "Zachowaj ostrożność przy udostępnianiu danych i otwieraniu załączników.",
        "suspicious": "Zweryfikuj prośbę przez znany, niezależny kanał kontaktu.",
        "dangerous": "Wstrzymaj działanie i zweryfikuj wiadomość z nadawcą przez niezależny kanał.",
    }
    return {
        "verdict": verdict,
        "risk": risk,
        "evidence": [],
        "explanation": f"Klasyfikacja na podstawie tematu i treści. Model {model_name} nie wyznacza przyczyn dla pojedynczych fragmentów tekstu.",
        "recommendation": recommendations[verdict],
    }
