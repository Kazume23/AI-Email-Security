import csv
import io
import json
import math
from pathlib import Path

from .artifacts import read_json, sha256_file
from .experiment_configs import valid_identifier
from .experiment_summary import summarize, summary_metrics_match
from .experiments import csv_cell


FILES = ("cases.jsonl", "cases.csv", "summary.json")
TABLE_METRICS = (
    "count",
    "success",
    "coverage",
    "complete_execution_coverage",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "tp",
    "tn",
    "fp",
    "fn",
    "unavailable",
    "engine_errors",
    "rejected",
    "preparation_errors",
    "limited_executions",
    "stage_unavailable",
    "stage_errors",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "scored_count",
    "mean_seconds",
    "median_seconds",
)
CALIBRATION_TABLE_METRICS = (
    "calibration_status",
    "brier_score",
    "expected_calibration_error",
)
OPERATIONAL_METRICS = (
    "all_case_correct_rate",
    "all_attack_detection_rate",
    "all_legitimate_clearance_rate",
    "unresolved",
    "missed_or_unresolved_attacks",
)


def valid_result(item):
    status, verdict, score = item.get("status"), item.get("verdict"), item.get("score")
    if status not in ("success", "error", "unavailable"):
        return False
    if (status == "success" and verdict not in ("safe", "suspicious", "dangerous")) or (
        status != "success" and verdict is not None
    ):
        return False
    if score is not None and (
        type(score) not in (int, float)
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or status != "success"
        or item.get("engine") == "qwen"
    ):
        return False
    return True


def load_experiment(folder):
    folder = Path(folder).resolve()
    run = read_json(folder / "run.json")
    if (
        run.get("run_id") != folder.name
        or not valid_identifier(run["run_id"])
        or run.get("status")
        not in ("completed", "interrupted", "running", "invalidated")
        or run.get("dataset_kind")
        not in ("demonstration", "development", "validation", "test", "independent")
    ):
        raise ValueError("Experiment directory does not match run identity")
    stored = read_json(folder / "summary.json")
    hashes = run.get("output_hashes")
    if hashes is not None:
        if set(hashes) != set(FILES) or any(
            sha256_file(folder / filename) != hashes[filename] for filename in FILES
        ):
            raise ValueError("Experiment outputs failed checksum verification")
    names = tuple(
        run.get("configuration_order") or run.get("engine_order") or stored["engines"]
    )
    if (
        not names
        or len(set(names)) != len(names)
        or not all(valid_identifier(name) for name in names)
    ):
        raise ValueError("Invalid recorded configuration identities")
    with (folder / "cases.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(
        type(row.get("label")) is not int
        or row["label"] not in (0, 1)
        or set(row.get("results", {})) != set(names)
        or any(
            not isinstance(item, dict) or not valid_result(item)
            for item in row["results"].values()
        )
        for row in rows
    ) or stored.get("count") != len(rows):
        raise ValueError("Experiment case data is inconsistent")
    summary = summarize(rows, names=names)
    if (
        "score_calibration" in stored
        or stored.get("metric_scope") == summary["metric_scope"]
    ) and not summary_metrics_match(stored, summary):
        raise ValueError("Stored metrics do not match recorded results")
    return {
        "run": run,
        "stored_summary": stored,
        "summary": summary,
        "rows": rows,
        "names": names,
        "integrity": "checksums_verified"
        if hashes is not None
        else "legacy_unverified",
    }


def configuration_kind(run):
    return {config["id"]: config["kind"] for config in run.get("configurations", [])}


def scope_note(report):
    run = report["run"]
    kind = run.get("dataset_kind")
    approved = run.get("independence", {}).get("approved_grouped_split")
    if kind == "demonstration":
        scope = "Demonstracja — nie jest niezależnym badaniem skuteczności."
    elif kind == "validation":
        scope = "Walidacja rozwojowa — nie jest końcowym testem."
    elif kind in ("test", "independent") and approved:
        scope = "Zatwierdzony odłożony podział badawczy."
    elif kind in ("test", "independent"):
        scope = "Niezależność danych deklarowana, niezweryfikowana."
    else:
        scope = "Dane rozwojowe — wynik nie jest końcową oceną."
    if report["integrity"] == "legacy_unverified":
        scope += " Starszy raport bez sum kontrolnych."
    if run.get("status") != "completed":
        scope += f" Stan przebiegu: {run.get('status') or 'nieznany'}."
    count = report["summary"].get("reported_qwen_generator_count", 0)
    if count:
        scope += f" Zadeklarowano generator z rodziny Qwen dla {count} przypadków; nie jest to niezależna ocena Qwen."
    return scope


def metric_records(report, *, grouped=False, dimension=None):
    summary, kinds = report["summary"], configuration_kind(report["run"])
    names = report["names"]
    if grouped:
        blocks = (
            (name, group, section)
            for name, partitions in summary["groups"].items()
            if dimension is None or name == dimension
            for group, section in partitions.items()
        )
    else:
        blocks = (
            ("overall", "all", summary),
            ("shared_successful", "all", summary["shared_successful"]),
        )
    records = []
    for dimension, group, section in blocks:
        for name in names:
            values = section["engines"][name]
            calibration = section["score_calibration"][name]
            records.append(
                {
                    "dimension": dimension,
                    "group": group,
                    "configuration": name,
                    "kind": kinds.get(name, "standalone"),
                    **{key: values.get(key) for key in TABLE_METRICS},
                    "calibration_status": calibration["status"],
                    "brier_score": calibration["brier_score"],
                    "expected_calibration_error": calibration[
                        "expected_calibration_error"
                    ],
                    **{
                        key: values["operational"].get(key)
                        for key in OPERATIONAL_METRICS
                    },
                }
            )
    return records


def metric_csv(report, *, grouped=False):
    records = metric_records(report, grouped=grouped)
    fields = (
        "dimension",
        "group",
        "configuration",
        "kind",
        *TABLE_METRICS,
        *CALIBRATION_TABLE_METRICS,
        *OPERATIONAL_METRICS,
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in records:
        writer.writerow({key: csv_cell(value) for key, value in row.items()})
    return buffer.getvalue()
