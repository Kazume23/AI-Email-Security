import csv
import hashlib
import json
import statistics
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from . import __version__
from .analyzer import ENGINES
from .artifacts import sha256_file
from .comparison import INPUT_PROFILES, compare, resolve_engines
from .config import ROOT, SETTINGS, project_path
from .eml_reader import InputError
from .evaluation import binary_metrics, ratio
from .experiment_configs import (
    configuration_metadata,
    prompt_records,
    uses_qwen,
    validate_configurations,
)
from .ollama_client import DIAGNOSTIC_FIELDS, ollama_snapshot
from .pipeline import prepare_eml, prepare_text
from .qwen_prompts import THREAT_CATEGORIES


def engine_summary(rows, name):
    items = [(row["label"], row["results"][name]) for row in rows]
    valid = [(label, item) for label, item in items if item["status"] == "success"]
    metrics = binary_metrics(
        [label for label, _ in valid],
        [item["verdict"] != "safe" for _, item in valid],
        undefined=None,
    )
    times = [item["seconds"] for _, item in items if item["seconds"] is not None]
    engine_errors = sum(
        row["results"][name]["status"] == "error" and row.get("input_error") is None
        for row in rows
    )
    return {
        "count": len(items),
        "success": len(valid),
        "coverage": ratio(len(valid), len(items)),
        "errors": sum(item["status"] == "error" for _, item in items),
        "engine_errors": engine_errors,
        "input_errors": sum(row.get("input_error") is not None for row in rows),
        "unavailable": sum(item["status"] == "unavailable" for _, item in items),
        **{key: metrics[key] for key in ("precision", "recall", "f1", "fpr")},
        "tp": metrics["true_positive"],
        "fp": metrics["false_positive"],
        "fn": metrics["false_negative"],
        "tn": metrics["true_negative"],
        "first_seconds": times[0] if times else None,
        "mean_seconds": statistics.mean(times) if times else None,
        "median_seconds": statistics.median(times) if times else None,
    }


def summarize(rows, engines=None, *, names=None):
    engines = resolve_engines(engines) if names is None else tuple(names)
    if not engines or len(set(engines)) != len(engines):
        raise ValueError("Invalid experiment result names")
    shared = [
        row
        for row in rows
        if all(row["results"][name]["status"] == "success" for name in engines)
    ]
    agreements = (
        sum(
            len({row["results"][name]["verdict"] for name in engines}) == 1
            for row in shared
        )
        if len(engines) > 1
        else 0
    )
    agreement_denominator = len(shared) if len(engines) > 1 else 0
    return {
        "count": len(rows),
        "engines": {name: engine_summary(rows, name) for name in engines},
        "agreement_count": agreements,
        "agreement_denominator": agreement_denominator,
        "agreement_rate": ratio(agreements, agreement_denominator),
        "input_errors": sum(row.get("input_error") is not None for row in rows),
        "shared_successful": {
            "count": len(shared),
            "coverage": ratio(len(shared), len(rows)),
            "classes": {
                str(label): sum(row["label"] == label for row in shared)
                for label in (0, 1)
            },
            "engines": {name: engine_summary(shared, name) for name in engines},
        },
    }


def read_manifest(path):
    cases, identifiers = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or not case["id"].strip()
        ):
            raise ValueError("Each case requires a nonempty string ID")
        if case["id"] in identifiers:
            raise ValueError("Duplicate case ID")
        if type(case.get("label")) is not int or case["label"] not in (0, 1):
            raise ValueError("Each case requires label 0 or 1")
        if not isinstance(case.get("path"), str) or not case["path"]:
            raise ValueError("Each case requires an EML path")
        for key in ("source", "category"):
            if case.get(key) is not None and not isinstance(case[key], str):
                raise ValueError("Source and category must be strings")
        identifiers.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError("Empty manifest")
    return cases


def pick(dictionary, keys):
    return {key: dictionary[key] for key in keys if key in dictionary}


def technical_result(item, label):
    result = {
        key: item.get(key)
        for key in (
            "engine",
            "model",
            "input_profile",
            "status",
            "verdict",
            "risk",
            "score",
            "thresholds",
            "seconds",
            "truncation",
            "role",
        )
    }
    error = item.get("error") or {}
    result["error_code"] = error.get("code")
    categories = item.get("categories")
    result["categories"] = (
        [category for category in THREAT_CATEGORIES if category in categories]
        if isinstance(categories, list)
        else None
    )
    result["correct"] = (
        int(item["verdict"] != "safe") == label if item["status"] == "success" else None
    )
    report = item.get("report") or {}
    diagnostics = report.get("diagnostics") or error.get("diagnostics") or {}
    setting_keys = (
        SETTINGS["training"]
        if item["engine"] == "keras"
        else (
            "max_depth",
            "n_estimators",
            "learning_rate",
            "random_state",
            "n_jobs",
            "objective",
            "tree_method",
            "device",
        )
    )
    result.update(
        {
            "model_sha256": report.get("model_sha256", diagnostics.get("model_sha256")),
            "dataset_id": report.get("dataset_id"),
            "architecture": report.get("architecture", diagnostics.get("architecture")),
            "experiment_id": report.get("experiment_id"),
            "vectorizer_sha256": report.get("vectorizer_sha256"),
            "language_scope": report.get("language_scope"),
            "research_profile": report.get("research_profile"),
            "training_data_origin": report.get("training_data_origin"),
            "model_settings": pick(report.get("model_settings") or {}, setting_keys)
            or None,
            "model_versions": pick(
                report.get("model_versions") or {},
                ("tensorflow", "keras", "xgboost", "scikit_learn"),
            )
            or None,
        }
    )
    keys = (
        (
            "tokens_before_limit",
            "token_limit",
            "tokens_used",
            "tokens_omitted",
            "oov_count",
            "used_oov_count",
            "used_oov_fraction",
            "full_text_processed",
            "load_seconds",
            "preparation_seconds",
            "inference_seconds",
            "total_seconds",
        )
        if item["engine"] == "keras"
        else (
            "known_features",
            "feature_count",
            "load_seconds",
            "preparation_seconds",
            "inference_seconds",
            "error_type",
        )
        if item["engine"] == "xgboost"
        else DIAGNOSTIC_FIELDS
    )
    result["diagnostics"] = pick(diagnostics, keys) or None
    return result


def git_state():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        diff = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        return {
            "commit": commit,
            "branch": branch or None,
            "dirty": bool(status),
            "diff_sha256": hashlib.sha256(diff).hexdigest(),
            "status_sha256": hashlib.sha256(status).hexdigest(),
            "untracked_count": sum(
                line.startswith(b"??") for line in status.splitlines()
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "diff_sha256": None,
            "status_sha256": None,
            "untracked_count": None,
        }


def library_versions():
    versions = {"python": sys.version.split()[0]}
    for name in (
        "tensorflow",
        "keras",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "streamlit",
        "xgboost-cpu",
        "py3langid",
        "pypdf",
        "defusedxml",
        "pywin32",
        "tldextract",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def case_row(case):
    row = {key: case.get(key) for key in ("id", "label", "source", "category")}
    row.update(
        input_sha256=None, input_error=None, parsing_seconds=None, total_seconds=None
    )
    return row


def eml_bytes(case, base):
    maximum = SETTINGS["limits"]["file_bytes"]
    with (base / case["path"]).open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise InputError("File exceeds the analysis limit")
    return raw


def rejected_result(engine, code="input_error"):
    return {
        "engine": engine,
        "status": "error",
        "verdict": None,
        "seconds": None,
        "correct": None,
        "error_code": code,
    }


def compare_case(case, base, input_profile, engines=None):
    engines = resolve_engines(engines)
    row = case_row(case)
    try:
        raw = eml_bytes(case, base)
        row["input_sha256"] = hashlib.sha256(raw).hexdigest()
        report = compare(raw, input_profile=input_profile, engines=engines)
        row.update(
            agreement=report["agreement"],
            parsing_seconds=report["parsing_seconds"],
            total_seconds=report["total_seconds"],
            results={
                name: technical_result(item, case["label"])
                for name, item in report["results"].items()
            },
        )
    except (OSError, InputError) as exc:
        row.update(
            input_error=type(exc).__name__,
            agreement=None,
            results={name: rejected_result(name) for name in engines},
        )
    return row


def evaluate_configuration(session, config, label):
    kind, profile = config["kind"], config["input_profile"]
    if kind == "standalone":
        item = session.independent(
            config["engine"], input_profile=profile, bundle_id=config["bundle_id"]
        )
        result = technical_result(item, label)
        result["execution_status"] = (
            "completed" if item["status"] == "success" else "incomplete"
        )
        result["component_seconds"] = (
            session.parsing_seconds
            + (session.technical_seconds if profile == "existing_systems" else 0)
            + item["seconds"]
        )
    else:
        if kind == "layered":
            bundles = config["bundles"]
            report = session.layered(
                engines=(*bundles, "qwen"),
                bundles=bundles,
                include_technical=profile == "existing_systems",
            )
        else:
            report = session.multiagent()
        result = technical_result(report["final"], label)
        result.update(
            execution_status=report["status"],
            component_seconds=report["component_seconds"],
            stages={
                name: technical_result(item, label)
                for name, item in report["results"].items()
            },
            stage_issues=report["stage_issues"],
            excluded_stages=report["excluded_stages"],
            final_seconds=report["final_seconds"],
        )
    result["configuration_kind"] = kind
    return result


def configured_case(case, base, configurations):
    row = case_row(case)
    started = perf_counter()
    try:
        raw = eml_bytes(case, base)
        row["input_sha256"] = hashlib.sha256(raw).hexdigest()
        session = prepare_eml(raw)
    except (OSError, InputError) as exc:
        row.update(
            input_error=type(exc).__name__,
            agreement=None,
            results={
                config["id"]: rejected_result(config["engine"])
                for config in configurations
            },
        )
        return row
    except Exception as exc:
        return preparation_failure(row, configurations, exc)
    return evaluate_prepared_case(row, session, configurations, started)


def configured_text_case(case, configurations):
    row = case_row(case)
    started = perf_counter()
    try:
        text = case["text"]
        row["input_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        session = prepare_text("", text)
    except InputError as exc:
        row.update(
            input_error=type(exc).__name__,
            agreement=None,
            results={
                config["id"]: rejected_result(config["engine"])
                for config in configurations
            },
        )
        return row
    except Exception as exc:
        return preparation_failure(row, configurations, exc)
    return evaluate_prepared_case(row, session, configurations, started)


def preparation_failure(row, configurations, exc):
    row.update(
        preparation_error=type(exc).__name__,
        agreement=None,
        results={
            config["id"]: rejected_result(config["engine"], "preparation_error")
            for config in configurations
        },
    )
    return row


def evaluate_prepared_case(row, session, configurations, started):
    results = {}
    for config in configurations:
        try:
            results[config["id"]] = evaluate_configuration(
                session, config, row["label"]
            )
        except Exception as exc:
            results[config["id"]] = rejected_result(
                config["engine"], type(exc).__name__
            )
    successful = [
        item["verdict"] for item in results.values() if item["status"] == "success"
    ]
    row.update(
        input_kind=session.mail.get("input_kind"),
        parsing_seconds=session.parsing_seconds,
        technical_seconds=session.technical_seconds,
        total_seconds=perf_counter() - started,
        agreement=len(set(successful)) == 1
        if len(successful) == len(results) and len(results) > 1
        else None,
        results=results,
    )
    return row


def consistent_snapshot(before, after):
    if before is None or after is None:
        return None
    if not before.get("digest") or not after.get("digest"):
        return None
    if before["digest"] != after["digest"]:
        return False
    if not before.get("version") or not after.get("version"):
        return None
    return before["version"] == after["version"]


def run_experiment(
    manifest,
    dataset_kind,
    limit=10,
    *,
    input_profile="existing_systems",
    engines=None,
    configurations=None,
):
    if (
        dataset_kind not in ("demonstration", "development", "independent")
        or type(limit) is not int
        or limit < 1
        or input_profile not in INPUT_PROFILES
    ):
        raise ValueError("Choose dataset kind, input profile and a positive limit")
    manifest = Path(manifest).resolve()
    cases = read_manifest(manifest)
    if configurations is None:
        names = resolve_engines(engines)
        has_qwen = "qwen" in names
        context = {
            "engine_order": list(names),
            "input_profiles": {
                name: "subject_body"
                if input_profile == "subject_body"
                else ENGINES[name]["input"]
                for name in names
            },
            "comparison_scope": "shared_subject_body"
            if input_profile == "subject_body"
            else "existing_systems_different_inputs",
            "system_prompts": prompt_records(("independent",)) if has_qwen else None,
        }

        def compare_one(case):
            return compare_case(case, manifest.parent, input_profile, names)
    else:
        if engines is not None or input_profile != "existing_systems":
            raise ValueError("Named and legacy configurations cannot be combined")
        configurations = validate_configurations(configurations)
        context = configuration_metadata(configurations)
        names = tuple(context["configuration_order"])
        has_qwen = uses_qwen(configurations)

        def compare_one(case):
            return configured_case(case, manifest.parent, configurations)

    return execute_run(
        cases,
        dataset_kind,
        limit,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        names=names,
        context=context,
        has_qwen=has_qwen,
        compare_one=compare_one,
    )


def runtime_configuration():
    fields = {
        "ollama": (
            "model",
            "timeout",
            "metadata_timeout",
            "context",
            "output_tokens",
            "input_reserve_tokens",
            "temperature",
        ),
        "keras": ("bundle",),
        "xgboost": ("bundle", "artifact_bytes", "vectorizer_bytes", "metadata_bytes"),
        "diagnostics": (
            "enabled",
            "save_logs",
            "text_influence_enabled",
            "max_fragments",
            "batch_size",
        ),
        "limits": (
            "file_bytes",
            "batch_files",
            "batch_bytes",
            "mime_parts",
            "mime_depth",
            "text_chars",
            "response_bytes",
        ),
        "language": (
            "minimum_words",
            "minimum_letters",
            "minimum_confidence",
            "segment_limit",
        ),
        "urls": ("max_links", "long_chars", "encoded_segments", "query_fields"),
        "attachments": (
            "max_count",
            "signature_bytes",
            "extract_max_files",
            "extract_file_bytes",
            "extract_chars",
            "extract_total_chars",
            "extract_timeout_seconds",
            "worker_memory_bytes",
            "pdf_max_pages",
            "pdf_stream_bytes",
            "pdf_object_limit",
            "pdf_tree_depth",
            "zip_max_entries",
            "zip_uncompressed_bytes",
            "zip_max_ratio",
            "xml_bytes",
            "xml_depth",
        ),
    }
    return {name: pick(SETTINGS.get(name, {}), keys) for name, keys in fields.items()}


def csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def execute_run(
    cases,
    dataset_kind,
    limit,
    *,
    manifest_sha256,
    names,
    context,
    has_qwen,
    compare_one,
    verify_integrity=None,
    expected_ollama=None,
):
    selected = cases[:limit]
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    folder = project_path("reports") / "experiments" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "run_id": run_id,
        "dataset_kind": dataset_kind,
        "independence": {
            "declared": dataset_kind == "independent",
            "keras_training_overlap": "not_verified",
            "qwen_pretraining_overlap": "unknown",
        },
        "manifest_sha256": manifest_sha256,
        "manifest_count": len(cases),
        "requested_limit": limit,
        "selected_count": len(selected),
        "selected_ids": [case["id"] for case in selected],
        "code_version": __version__,
        "code": git_state(),
        "configuration": runtime_configuration(),
        "libraries": library_versions(),
        "ollama_start": ollama_snapshot() if has_qwen else None,
        "status": "running",
        **context,
    }
    run_path = folder / "run.json"
    run_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    fields = [
        "id",
        "label",
        "source",
        "category",
        "configuration",
        "engine",
        "model",
        "status",
        "execution_status",
        "verdict",
        "score",
        "seconds",
        "component_seconds",
        "correct",
        "error_code",
    ]
    try:
        if (
            expected_ollama is not None
            and consistent_snapshot(expected_ollama, metadata["ollama_start"])
            is not True
        ):
            raise ValueError("Ollama digest or version changed before the frozen run")
        with (
            (folder / "cases.jsonl").open("x", encoding="utf-8") as stream,
            (folder / "cases.csv").open("x", newline="", encoding="utf-8") as table,
        ):
            writer = csv.DictWriter(table, fieldnames=fields)
            writer.writeheader()
            for case in selected:
                row = compare_one(case)
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                stream.flush()
                for name, item in row["results"].items():
                    values = {**row, **item, "configuration": name}
                    writer.writerow({key: csv_cell(values.get(key)) for key in fields})
                table.flush()
                rows.append(row)
        metadata["ollama_end"] = ollama_snapshot() if has_qwen else None
        metadata["ollama_snapshot_consistent"] = consistent_snapshot(
            metadata["ollama_start"], metadata["ollama_end"]
        )
        if verify_integrity is not None:
            try:
                integrity = bool(verify_integrity(metadata))
            except Exception:
                integrity = False
            metadata["integrity_consistent"] = integrity and (
                not has_qwen or metadata["ollama_snapshot_consistent"] is True
            )
        metadata["status"] = (
            "invalidated"
            if metadata.get("integrity_consistent") is False
            else "completed"
        )
    finally:
        if metadata["status"] == "running":
            metadata["status"] = "interrupted"
        (folder / "summary.json").write_text(
            json.dumps(
                {
                    "dataset_kind": dataset_kind,
                    "run_status": metadata["status"],
                    **summarize(rows, names=names),
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        metadata["output_hashes"] = {
            filename: sha256_file(folder / filename)
            for filename in ("cases.jsonl", "cases.csv", "summary.json")
            if (folder / filename).is_file()
        }
        run_path.write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
        )
    return folder
