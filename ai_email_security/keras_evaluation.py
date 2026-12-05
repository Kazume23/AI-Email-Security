import math
import statistics
from collections import Counter, defaultdict
from time import perf_counter

from .evaluation import classify_score, evaluate_scores, ratio
from .experiment_metrics import wilson
from .keras_client import predict_scores
from .keras_diagnostics import input_stats_batch


def collect_predictions(model, frame, batch_size):
    rows = []
    timing = {"inference_seconds": 0.0, "diagnostics_seconds": 0.0}
    started = perf_counter()
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        texts = batch["text"].tolist()
        stats, scores, error = None, None, None
        timer = perf_counter()
        try:
            stats = input_stats_batch(model, texts)
        except Exception as exc:
            error = type(exc).__name__
        timing["diagnostics_seconds"] += perf_counter() - timer
        if stats is not None:
            timer = perf_counter()
            try:
                scores = predict_scores(model, texts)
            except Exception as exc:
                error = type(exc).__name__
            timing["inference_seconds"] += perf_counter() - timer
        fields = ["digest", "group", "label", "source", "category"]
        fields.extend(key for key in ("language", "data_origin") if key in batch)
        details = batch[fields].to_dict("records")
        for index, item in enumerate(details):
            item.update(stats[index] if stats is not None else {})
            score = float(scores[index]) if scores is not None else None
            valid = (
                score is not None
                and math.isfinite(score)
                and 0 <= score <= 1
                and item.get("tokens_used", 0) > 0
            )
            item.update(
                score=score if valid else None,
                status="success" if valid else "error",
                error_code=None if valid else error or "empty_or_invalid_score",
            )
            rows.append(item)
    timing["total_seconds"] = perf_counter() - started
    timing["seconds_per_message_in_batch"] = ratio(
        timing["inference_seconds"], len(rows)
    )
    return rows, timing


def score_summary(rows, thresholds):
    report = evaluate_scores(
        [row["label"] for row in rows],
        [row["score"] if row["score"] is not None else float("nan") for row in rows],
        thresholds,
    )
    for name in ("warnings", "strong_alerts"):
        metrics = report[name]
        metrics["fpr_ci95"] = wilson(
            metrics["false_positive"],
            metrics["false_positive"] + metrics["true_negative"],
        )
        metrics["recall_ci95"] = wilson(
            metrics["true_positive"],
            metrics["true_positive"] + metrics["false_negative"],
        )
    report["truncated_messages"] = sum(row.get("tokens_omitted", 0) > 0 for row in rows)
    report["known_token_counts"] = sum("tokens_used" in row for row in rows)
    return report


def describe_scores(rows, field="score"):
    values = [row[field] for row in rows if row.get(field) is not None]
    return {
        "count": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def length_band(count):
    if count is None:
        return "unknown"
    if count <= 32:
        return "0-32"
    if count <= 128:
        return "33-128"
    if count <= 512:
        return "129-512"
    return "over_512"


def oov_band(fraction):
    if fraction is None:
        return "unknown"
    if fraction == 0:
        return "zero"
    if fraction <= 0.1:
        return "up_to_10_percent"
    if fraction <= 0.3:
        return "10_to_30_percent"
    return "over_30_percent"


def classify_predictions(rows, thresholds):
    for row in rows:
        verdict = (
            classify_score(row["score"], thresholds)[0]
            if row["status"] == "success"
            else None
        )
        row["verdict"] = verdict
        row["correct"] = (
            int(verdict != "safe") == row["label"] if verdict is not None else None
        )
        row["length_band"] = length_band(row.get("tokens_before_limit"))
        row["oov_band"] = oov_band(row.get("used_oov_fraction"))
        row["outcome"] = (
            "analysis_error"
            if verdict is None
            else "correct"
            if row["correct"]
            else "incorrect"
        )
    return rows


def summarize_predictions(rows, thresholds, timing):
    classify_predictions(rows, thresholds)
    result = score_summary(rows, thresholds)
    representatives = {}
    for row in sorted(rows, key=lambda item: item["digest"]):
        representatives.setdefault(row["group"], row)
    result["group_representatives"] = score_summary(
        list(representatives.values()), thresholds
    )
    result["group_interval_method"] = "one_preselected_record_per_group_lowest_digest"
    result["timing"] = timing
    result["errors_by_code"] = dict(
        Counter(row["error_code"] for row in rows if row["error_code"])
    )
    result["scores_by_label"] = {
        str(label): describe_scores([row for row in rows if row["label"] == label])
        for label in (0, 1)
    }
    result["by"] = {
        field: stratified_summary(rows, thresholds, field)
        for field in (
            "source",
            "category",
            "language",
            "data_origin",
            "length_band",
            "oov_band",
            "outcome",
        )
    }
    return result


def stratified_summary(rows, thresholds, field):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or "unknown")].append(row)
    return {
        key: {
            **score_summary(subset, thresholds),
            "score_distribution": describe_scores(subset),
            "token_distribution": describe_scores(subset, "tokens_before_limit"),
            "oov_distribution": describe_scores(subset, "used_oov_fraction"),
        }
        for key, subset in groups.items()
    }


def mean_and_spread(values):
    defined = [value for value in values if value is not None]
    return {
        "mean": statistics.mean(defined) if defined else None,
        "std": statistics.stdev(defined) if len(defined) > 1 else None,
        "defined_runs": len(defined),
    }


def family_metrics(members, key):
    summary = {
        metric: mean_and_spread([run[key]["warnings"].get(metric) for run in members])
        for metric in (
            "precision",
            "recall",
            "f1",
            "fpr",
            "true_positive",
            "true_negative",
            "false_positive",
            "false_negative",
        )
    }
    summary.update(
        {
            metric: mean_and_spread([run[key].get(metric) for run in members])
            for metric in (
                "suspicious_fraction",
                "coverage",
                "analysis_errors",
                "truncated_messages",
            )
        }
    )
    summary["training_seconds"] = mean_and_spread(
        [run.get("training_seconds") for run in members]
    )
    summary["inference_seconds"] = mean_and_spread(
        [run[key].get("timing", {}).get("inference_seconds") for run in members]
    )
    return summary


def select_candidate(baseline, runs, seeds):
    reference = baseline["validation"]["warnings"]
    if (
        baseline["validation"]["coverage"] != 1
        or reference["recall"] is None
        or reference["fpr"] is None
    ):
        raise ValueError("Incomplete baseline validation")
    families, qualified = {}, []
    for architecture in ("average", "conv1d"):
        members = [run for run in runs if run["architecture"] == architecture]
        if len(members) != len(seeds) or {
            run["settings"]["seed"] for run in members
        } != set(seeds):
            raise ValueError("All preregistered seeds are required")
        summary = family_metrics(members, "validation")
        passes = (
            all(
                run["validation"]["coverage"] == 1
                and run["validation"]["warnings"]["recall"] >= reference["recall"]
                for run in members
            )
            and summary["fpr"]["mean"] < reference["fpr"]
        )
        families[architecture] = {**summary, "qualified": passes}
        if passes:
            qualified.append(architecture)
    selected = baseline
    if qualified:
        family = min(
            qualified,
            key=lambda arch: (families[arch]["fpr"]["mean"], arch != "average"),
        )
        selected = min(
            (run for run in runs if run["architecture"] == family),
            key=lambda run: (
                run["validation"]["warnings"]["fpr"],
                -run["validation"]["warnings"]["recall"],
                run["settings"]["seed"],
            ),
        )
    return {
        "selected_model": selected["model_id"],
        "families": families,
        "recall_floor": reference["recall"],
    }
