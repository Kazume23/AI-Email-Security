import math
import statistics
from collections import Counter, defaultdict

from .comparison import resolve_engines
from .evaluation import binary_metrics, ratio, score_calibration, warning_quality
from .experiment_metrics import wilson


STRATA = (
    "language",
    "data_origin",
    "ai_generation",
    "generation_method",
    "category",
    "source",
    "campaign",
)


def class_counts(labels):
    counts = Counter(labels)
    return {str(label): counts[label] for label in (0, 1)}


def continuous_scores(rows, name):
    pairs = []
    for row in rows:
        item = row["results"][name]
        score = item.get("score")
        if (
            item["status"] == "success"
            and type(score) in (float, int)
            and math.isfinite(score)
            and 0 <= score <= 1
        ):
            pairs.append((row["label"], float(score)))
    return pairs


def continuous_metrics(rows, name):
    pairs = continuous_scores(rows, name)
    labels = [label for label, _ in pairs]
    scores = [score for _, score in pairs]
    calibration = score_calibration(labels, scores, len(rows))
    metrics = {
        "roc_auc": None,
        "pr_auc": None,
        "average_precision": None,
        "scored_count": calibration["count"],
        "scored_classes": calibration["classes"],
        "scored_coverage": calibration["coverage"],
        "ranking_status": calibration["status"],
    }
    if calibration["status"] != "computed":
        return metrics, calibration
    try:
        from sklearn.metrics import (
            auc,
            average_precision_score,
            precision_recall_curve,
            roc_auc_score,
        )
    except ImportError:
        metrics["ranking_status"] = "dependency_unavailable"
        return metrics, calibration
    precision, recall, _ = precision_recall_curve(labels, scores)
    metrics.update(
        roc_auc=float(roc_auc_score(labels, scores)),
        pr_auc=float(auc(recall, precision)),
        average_precision=float(average_precision_score(labels, scores)),
        ranking_status="computed",
    )
    return metrics, calibration


def classification_metrics(labels, predicted):
    metrics = binary_metrics(labels, predicted, undefined=None)
    tp, tn, fp, fn = (
        metrics[name]
        for name in (
            "true_positive",
            "true_negative",
            "false_positive",
            "false_negative",
        )
    )
    return {
        **{key: metrics[key] for key in ("precision", "recall", "f1", "fpr")},
        "accuracy": ratio(tp + tn, len(labels)),
        "fnr": ratio(fn, tp + fn),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "fpr_ci95": wilson(fp, fp + tn),
        "recall_ci95": wilson(tp, tp + fn),
        "denominators": {
            "accuracy": len(labels),
            "precision": tp + fp,
            "recall": tp + fn,
            "f1": 2 * tp + fp + fn,
            "fpr": tn + fp,
            "fnr": tp + fn,
        },
    }


def quality_record(metrics, coverage, complete_coverage):
    quality = warning_quality(
        {
            "coverage": coverage,
            "warnings": {
                "false_positive": metrics["fp"],
                "false_negative": metrics["fn"],
                "true_positive": metrics["tp"],
                "true_negative": metrics["tn"],
            },
        }
    )
    complete = complete_coverage == 1
    return {
        **quality,
        "complete_selected_stages": complete,
        "passes": quality["passes"] and complete,
    }


def engine_summary(rows, name):
    items = [(row, row["results"][name]) for row in rows]
    valid = [(row["label"], item) for row, item in items if item["status"] == "success"]
    labels = [label for label, _ in valid]
    predictions = [item["verdict"] for _, item in valid]
    metrics = classification_metrics(
        labels, [verdict != "safe" for verdict in predictions]
    )
    alerts = classification_metrics(
        labels, [verdict == "dangerous" for verdict in predictions]
    )
    statuses = Counter(item["status"] for _, item in items)
    executions = Counter(
        item.get("execution_status")
        or ("completed" if item["status"] == "success" else "incomplete")
        for _, item in items
    )
    stages = Counter(
        stage["status"]
        for _, item in items
        for stage in item.get("stages", {}).values()
    )
    input_errors = sum(row.get("input_error") is not None for row in rows)
    preparation_errors = sum(row.get("preparation_error") is not None for row in rows)
    engine_errors = sum(
        item["status"] == "error"
        and row.get("input_error") is None
        and row.get("preparation_error") is None
        for row, item in items
    )
    times = [
        measured
        for _, item in items
        if (measured := item.get("component_seconds", item.get("seconds"))) is not None
    ]
    all_classes, valid_classes = (
        class_counts(row["label"] for row in rows),
        class_counts(labels),
    )
    coverage = ratio(len(valid), len(rows))
    complete = ratio(executions["completed"], len(rows))
    verdicts = Counter(predictions)
    ranking, calibration = continuous_metrics(rows, name)
    return {
        "count": len(rows),
        "success": len(valid),
        "coverage": coverage,
        "complete_execution_count": executions["completed"],
        "complete_execution_coverage": complete,
        "limited_executions": executions["limited"],
        "errors": statuses["error"],
        "engine_errors": engine_errors,
        "input_errors": input_errors,
        "rejected": input_errors,
        "preparation_errors": preparation_errors,
        "unavailable": statuses["unavailable"],
        "stage_unavailable": stages["unavailable"],
        "stage_errors": stages["error"],
        "classes": all_classes,
        "successful_classes": valid_classes,
        **metrics,
        **ranking,
        "strong_alerts": alerts,
        "verdict_counts": {
            name: verdicts[name] for name in ("safe", "suspicious", "dangerous")
        },
        "suspicious_fraction": ratio(verdicts["suspicious"], len(valid)),
        "operational": {
            "all_cases": len(rows),
            "correct_resolved": metrics["tp"] + metrics["tn"],
            "all_case_correct_rate": ratio(metrics["tp"] + metrics["tn"], len(rows)),
            "all_attack_detection_rate": ratio(metrics["tp"], all_classes["1"]),
            "all_legitimate_clearance_rate": ratio(metrics["tn"], all_classes["0"]),
            "false_alarm_fraction_all_negatives": ratio(
                metrics["fp"], all_classes["0"]
            ),
            "unresolved": len(rows) - len(valid),
            "unresolved_positive": all_classes["1"] - valid_classes["1"],
            "unresolved_negative": all_classes["0"] - valid_classes["0"],
            "missed_or_unresolved_attacks": all_classes["1"] - metrics["tp"],
        },
        "warning_quality": quality_record(metrics, coverage, complete),
        "timing_basis": "component_sum_when_available_otherwise_engine_seconds",
        "timed_count": len(times),
        "first_seconds": times[0] if times else None,
        "mean_seconds": statistics.mean(times) if times else None,
        "median_seconds": statistics.median(times) if times else None,
    }, calibration


def engine_summaries(rows, names):
    metrics, calibration = {}, {}
    for name in names:
        metrics[name], calibration[name] = engine_summary(rows, name)
    return metrics, calibration


def summary_core(rows, names):
    shared = [
        row
        for row in rows
        if all(row["results"][name]["status"] == "success" for name in names)
    ]
    denominator = len(shared) if len(names) > 1 else 0
    agreements = (
        sum(
            len({row["results"][name]["verdict"] for name in names}) == 1
            for row in shared
        )
        if denominator
        else 0
    )
    metrics, calibration = engine_summaries(rows, names)
    shared_metrics, shared_calibration = (
        (metrics, calibration)
        if len(shared) == len(rows)
        else engine_summaries(shared, names)
    )
    return {
        "count": len(rows),
        "classes": class_counts(row["label"] for row in rows),
        "reported_qwen_generator_count": sum(
            row.get("qwen_generator_reported") is True for row in rows
        ),
        "engines": metrics,
        "score_calibration": calibration,
        "agreement_count": agreements,
        "agreement_denominator": denominator,
        "agreement_rate": ratio(agreements, denominator),
        "input_errors": sum(row.get("input_error") is not None for row in rows),
        "preparation_errors": sum(
            row.get("preparation_error") is not None for row in rows
        ),
        "shared_successful": {
            "count": len(shared),
            "coverage": ratio(len(shared), len(rows)),
            "classes": class_counts(row["label"] for row in shared),
            "engines": shared_metrics,
            "score_calibration": shared_calibration,
        },
    }


def summarize(rows, engines=None, *, names=None):
    names = resolve_engines(engines) if names is None else tuple(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Invalid experiment result names")
    overall = summary_core(rows, names)
    limitations = []
    if overall["reported_qwen_generator_count"]:
        limitations.append(
            "Część przykładów ma zadeklarowanego generatora z rodziny Qwen. Ocena Qwen na tych danych nie jest niezależnym porównaniem generacji i wykrywania; dokładna zależność modeli nie została zweryfikowana."
        )
    groups = {key: defaultdict(list) for key in STRATA}
    for row in rows:
        for key in STRATA:
            groups[key][row.get(key) or "unknown"].append(row)
    return {
        **overall,
        "limitations": limitations,
        "language_basis_counts": dict(
            Counter(row.get("language_basis", "unknown") for row in rows)
        ),
        "groups": {
            key: {
                group: overall if len(part) == len(rows) else summary_core(part, names)
                for group, part in partitions.items()
            }
            for key, partitions in groups.items()
        },
        "metric_scope": "conditional_on_success_plus_separate_operational_metrics_all_cases",
    }


def summary_metrics_match(stored, computed):
    if "score_calibration" in stored:
        return all(
            key in stored and stored[key] == value for key, value in computed.items()
        )
    return stored.get("engines") == computed["engines"]
