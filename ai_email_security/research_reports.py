import csv
import io
import json
from pathlib import Path

from .artifacts import read_json, sha256_file
from .experiment_configs import valid_identifier
from .experiment_summary import summarize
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
OPERATIONAL_METRICS = (
    "all_case_correct_rate",
    "all_attack_detection_rate",
    "all_legitimate_clearance_rate",
    "unresolved",
    "missed_or_unresolved_attacks",
)


def load_experiment(folder):
    folder = Path(folder).resolve()
    run = read_json(folder / "run.json")
    if run.get("run_id") != folder.name:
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
        for row in rows
    ) or stored.get("count") != len(rows):
        raise ValueError("Experiment case data is inconsistent")
    summary = summarize(rows, names=names)
    if (
        stored.get("metric_scope") == summary["metric_scope"]
        and stored["engines"] != summary["engines"]
    ):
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


def metric_records(report, *, grouped=False):
    summary, kinds = report["summary"], configuration_kind(report["run"])
    names = report["names"]
    if grouped:
        blocks = (
            (dimension, group, section["engines"])
            for dimension, partitions in summary["groups"].items()
            for group, section in partitions.items()
        )
    else:
        blocks = (
            ("overall", "all", summary["engines"]),
            ("shared_successful", "all", summary["shared_successful"]["engines"]),
        )
    records = []
    for dimension, group, metrics in blocks:
        for name in names:
            values = metrics[name]
            records.append(
                {
                    "dimension": dimension,
                    "group": group,
                    "configuration": name,
                    "kind": kinds.get(name, "standalone"),
                    **{key: values.get(key) for key in TABLE_METRICS},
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
        *OPERATIONAL_METRICS,
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in records:
        writer.writerow({key: csv_cell(value) for key, value in row.items()})
    return buffer.getvalue()
