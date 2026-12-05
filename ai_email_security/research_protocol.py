import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import (
    artifact_fingerprint,
    bundle_directory,
    read_json,
    sha256_file,
    write_json,
)
from .config import SETTINGS, project_path
from .evaluation import FALSE_ALARM_COST, MISSED_ATTACK_COST
from .experiment_configs import (
    configuration_metadata,
    model_dependencies,
    uses_qwen,
    validate_configurations,
)
from .experiment_summary import summary_metrics_match
from .experiments import (
    configured_text_case,
    consistent_snapshot,
    execute_run,
    git_state,
    library_versions,
    runtime_configuration,
    summarize,
)
from .ollama_client import MODEL, ollama_snapshot
from .text_features import PREPROCESSING_VERSION
from training_data import (
    approved_training_manifest,
    assert_training_disjoint,
    load_training_split,
)


FREEZE_SCHEMA = "comparison-freeze-v1"
FINAL_SPLITS = ("test", "independent")
QUALITY_POLICY = {
    "warning_positive": ["suspicious", "dangerous"],
    "false_alarm_cost": FALSE_ALARM_COST,
    "missed_attack_cost": MISSED_ATTACK_COST,
    "criterion": "loss_below_both_trivial_policies",
    "require_both_classes": True,
    "require_full_coverage": True,
    "require_complete_selected_stages": True,
    "scope": "minimum_research_pilot_not_production_guarantee",
}


def artifact_fingerprints(configurations, manifest, manifest_hash):
    results = {}
    for engine, bundle in model_dependencies(configurations):
        root = project_path("models")
        if engine == "xgboost":
            root /= "xgboost"
        directory = bundle_directory(root, bundle)
        artifact_name = "model.keras" if engine == "keras" else "model.ubj"
        files = ("metadata.json", artifact_name)
        if engine == "xgboost":
            files += ("vectorizer.json",)
        artifact_fingerprint(directory, files)
        metadata = read_json(directory / "metadata.json")
        hashes = {name: sha256_file(directory / name) for name in files}
        if (
            metadata["model_id"] != bundle
            or metadata["preprocessing"] != PREPROCESSING_VERSION
            or metadata["model_sha256"] != hashes[artifact_name]
            or engine == "xgboost"
            and metadata["vectorizer_sha256"] != hashes["vectorizer.json"]
        ):
            raise ValueError("Artifact identity or checksum mismatch")
        historical = SETTINGS["experiment"]
        if (
            engine == "keras"
            and bundle == historical["baseline_id"]
            and hashes[artifact_name] == historical["baseline_sha256"]
        ):
            overlap = "historical_overlap_audited"
        elif (
            metadata.get("dataset_manifest_sha256") == manifest_hash
            and metadata.get("training_split_sha256")
            == manifest["splits"]["train"]["sha256"]
        ):
            overlap = "same_verified_training_split"
        else:
            raise ValueError(
                "Classifier training provenance is not verified for this corpus"
            )
        results[f"{engine}:{bundle}"] = {
            "engine": engine,
            "bundle_id": bundle,
            "hashes": hashes,
            "model_sha256": hashes[artifact_name],
            "training_overlap": overlap,
        }
    return results


def prepared_cases(frame):
    records = frame.to_dict("records")
    for record in records:
        record["id"] = record["digest"]
        record["label"] = int(record["label"])
    return records


def read_verified_rows(folder, info):
    filenames = ("cases.jsonl", "cases.csv", "summary.json")
    if set(info.get("output_hashes", {})) != set(filenames):
        raise ValueError("Incomplete recorded validation outputs")
    for name in filenames:
        if sha256_file(folder / name) != info["output_hashes"][name]:
            raise ValueError("Validation output checksum mismatch")
    rows = [
        json.loads(line)
        for line in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return rows, read_json(folder / "summary.json")


def observed_artifacts(rows, names):
    observed = set()
    for row in rows:
        for name in names:
            item = row["results"][name]
            for result in (item, *item.get("stages", {}).values()):
                if result["status"] == "success" and result.get("model_sha256"):
                    observed.add(
                        (result["engine"], result["model"], result["model_sha256"])
                    )
    return observed


def matches_case_rows(rows, cases):
    return len(rows) == len(cases) and all(
        row["id"] == case["id"]
        and row["label"] == case["label"]
        and row["input_sha256"]
        == hashlib.sha256(case["text"].encode("utf-8")).hexdigest()
        and row.get("language_declared") == case.get("language")
        and row.get("data_origin") == case.get("data_origin", "unknown")
        for row, case in zip(rows, cases, strict=True)
    )


def result_identity(item, engine, bundle, fingerprints):
    if item.get("engine") != engine:
        return False
    if item["status"] != "success":
        return item.get("verdict") is None
    if engine == "qwen":
        return (
            item.get("model") == MODEL
            and (item.get("diagnostics") or {}).get("response_model") == MODEL
        )
    expected = fingerprints[f"{engine}:{bundle}"]
    return (
        item.get("model") == bundle
        and item.get("model_sha256") == expected["model_sha256"]
    )


def verified_result_identities(rows, configurations, fingerprints):
    for row in rows:
        for config in configurations:
            item = row["results"][config["id"]]
            if not result_identity(
                item, config["engine"], config.get("bundle_id"), fingerprints
            ):
                return False
            kind = config["kind"]
            if kind == "standalone":
                continue
            expected = (
                {**config["bundles"], "qwen": None}
                if kind == "layered"
                else {"social": None, "technical": None}
            )
            stages = item.get("stages")
            if stages is None:
                if item["status"] == "success":
                    return False
                continue
            if set(stages) != set(expected) or item.get("role") != (
                "final" if kind == "layered" else "verifier"
            ):
                return False
            if any(
                not result_identity(
                    stages[stage],
                    stage if kind == "layered" else "qwen",
                    bundle,
                    fingerprints,
                )
                for stage, bundle in expected.items()
            ):
                return False
    return True


def validate_run_context(info, dataset_hash, profile, manifest):
    if (
        info.get("status") != "completed"
        or info.get("integrity_consistent") is not True
        or info.get("prepared_split") != "validation"
        or info.get("dataset_profile") != profile
        or info.get("manifest_sha256") != dataset_hash
        or info.get("selected_count") != manifest["splits"]["validation"]["rows"]
        or info.get("quality_policy") != QUALITY_POLICY
        or info.get("code") != git_state()
        or info["code"].get("dirty") is not False
        or not info["code"].get("commit")
        or info.get("configuration") != runtime_configuration()
        or info.get("libraries") != library_versions()
    ):
        raise ValueError(
            "Complete, intact validation with the unchanged clean code is required"
        )


def build_freeze_record(
    validation, dataset, manifest, manifest_hash, profile, configurations
):
    info_path = validation / "run.json"
    info = read_json(info_path)
    if info.get("run_id") != validation.name:
        raise ValueError("Validation run identity mismatch")
    validate_run_context(info, manifest_hash, profile, manifest)
    candidates = validate_configurations(info["configurations"])
    recorded = {config["id"]: config for config in candidates}
    if any(recorded.get(config["id"]) != config for config in configurations):
        raise ValueError(
            "Only configurations already evaluated on validation may be frozen"
        )
    if any(
        info.get(key) != value
        for key, value in configuration_metadata(candidates).items()
    ):
        raise ValueError("Validation instructions differ from current instructions")
    rows, summary = read_verified_rows(validation, info)
    frame = load_training_split(dataset, manifest, "validation")
    if info["selected_ids"] != frame["digest"].tolist() or not matches_case_rows(
        rows, prepared_cases(frame)
    ):
        raise ValueError("Validation cases differ from the approved partition")
    computed = summarize(rows, names=info["configuration_order"])
    if not summary_metrics_match(summary, computed):
        raise ValueError("Validation metrics do not match recorded predictions")
    names = [config["id"] for config in configurations]
    metrics = {name: computed["engines"][name] for name in names}
    if any(value["success"] == 0 for value in metrics.values()):
        raise ValueError(
            "A frozen configuration must have a successful validation analysis"
        )
    fingerprints = artifact_fingerprints(configurations, manifest, manifest_hash)
    if any(
        info["artifact_fingerprints"].get(key) != value
        for key, value in fingerprints.items()
    ):
        raise ValueError("Selected artifacts changed since validation")
    if not verified_result_identities(rows, configurations, fingerprints):
        raise ValueError(
            "Recorded inference identities do not match selected artifacts"
        )
    observed = observed_artifacts(rows, names)
    if any(
        (item["engine"], item["bundle_id"], item["model_sha256"]) not in observed
        for item in fingerprints.values()
    ):
        raise ValueError(
            "Selected classifier was not successfully observed during validation"
        )
    snapshot = None
    if uses_qwen(configurations):
        snapshot = info["ollama_start"]
        if (
            info.get("ollama_snapshot_consistent") is not True
            or consistent_snapshot(snapshot, ollama_snapshot()) is not True
        ):
            raise ValueError("Qwen digest or Ollama version changed after validation")
    return {
        "schema_version": FREEZE_SCHEMA,
        "validation_run_id": validation.name,
        "validation_run_sha256": sha256_file(info_path),
        "dataset_manifest_sha256": manifest_hash,
        "dataset_profile": profile,
        "configurations": configurations,
        "configuration_metadata": configuration_metadata(configurations),
        "artifacts": fingerprints,
        "ollama": snapshot,
        "code": info["code"],
        "runtime_configuration": info["configuration"],
        "libraries": info["libraries"],
        "quality_policy": QUALITY_POLICY,
        "validation_quality": {
            name: metrics[name]["warning_quality"] for name in names
        },
    }


def freeze_comparison(validation_run, dataset, configurations, profile=None):
    validation, dataset = Path(validation_run).resolve(), Path(dataset).resolve()
    configurations = validate_configurations(configurations)
    manifest = approved_training_manifest(dataset, profile)
    manifest_hash = sha256_file(dataset / "manifest.json")
    record = build_freeze_record(
        validation,
        dataset,
        manifest,
        manifest_hash,
        profile or "real_en_abc",
        configurations,
    )
    target = validation / "frozen.json"
    write_json(target, {**record, "frozen_at": datetime.now(timezone.utc).isoformat()})
    return target


def verified_freeze(path, dataset, manifest, manifest_hash, profile, configurations):
    path = Path(path).resolve()
    if path.name != "frozen.json":
        raise ValueError("Use the original frozen.json from the validation run")
    record = read_json(path)
    expected = build_freeze_record(
        path.parent, dataset, manifest, manifest_hash, profile, configurations
    )
    if {
        key: value for key, value in record.items() if key != "frozen_at"
    } != expected or not record.get("frozen_at"):
        raise ValueError(
            "Frozen experiment selection does not match the validated state"
        )
    return path, record


def run_prepared_experiment(
    dataset, split, limit, configurations, *, profile=None, frozen=None
):
    if (
        split not in ("validation", *FINAL_SPLITS)
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("Choose a supported split and positive explicit limit")
    configurations = validate_configurations(configurations)
    dataset = Path(dataset).resolve()
    manifest = approved_training_manifest(dataset, profile)
    manifest_hash = sha256_file(dataset / "manifest.json")
    profile_name = profile or "real_en_abc"
    fingerprints = artifact_fingerprints(configurations, manifest, manifest_hash)
    claim = None
    expected_ollama = None
    if split in FINAL_SPLITS:
        if frozen is None or limit < manifest["splits"][split]["rows"]:
            raise ValueError(
                "Final evaluation requires a frozen selection and an explicit limit covering the entire split"
            )
        freeze_path, selection = verified_freeze(
            frozen, dataset, manifest, manifest_hash, profile_name, configurations
        )
        claim = freeze_path.parent / f"final-{split}.json"
        write_json(
            claim,
            {
                "freeze_sha256": sha256_file(freeze_path),
                "split": split,
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        expected_ollama = selection["ollama"]
    elif frozen is not None:
        raise ValueError("Validation does not use a frozen selection")
    parts = {
        name: load_training_split(dataset, manifest, name)
        for name in dict.fromkeys(("train", "validation", split))
    }
    assert_training_disjoint(parts, manifest)
    cases = prepared_cases(parts[split])
    context = {
        **configuration_metadata(configurations),
        "dataset_profile": profile_name,
        "prepared_split": split,
        "split_sha256": manifest["splits"][split]["sha256"],
        "input_representation": "normalized_corpus_text_no_original_headers",
        "artifact_fingerprints": fingerprints,
        "quality_policy": QUALITY_POLICY,
        "independence": {
            "declared": split == "independent",
            "approved_grouped_split": True,
            "classifier_training_overlap": {
                key: value["training_overlap"] for key, value in fingerprints.items()
            },
            "qwen_pretraining_overlap": "unknown",
        },
    }
    if claim is not None:
        context["frozen_selection_sha256"] = sha256_file(freeze_path)
        context["validation_run_id"] = selection["validation_run_id"]

    def integrity(info, rows):
        return (
            sha256_file(dataset / "manifest.json") == manifest_hash
            and sha256_file(dataset / f"{split}.jsonl")
            == manifest["splits"][split]["sha256"]
            and artifact_fingerprints(configurations, manifest, manifest_hash)
            == fingerprints
            and info["code"] == git_state()
            and info["configuration"] == runtime_configuration()
            and info["libraries"] == library_versions()
            and matches_case_rows(rows, cases[:limit])
            and verified_result_identities(rows, configurations, fingerprints)
        )

    output = execute_run(
        cases,
        split,
        limit,
        manifest_sha256=manifest_hash,
        names=context["configuration_order"],
        context=context,
        has_qwen=uses_qwen(configurations),
        compare_one=lambda case: configured_text_case(case, configurations),
        verify_integrity=integrity,
        expected_ollama=expected_ollama,
    )
    if claim is not None:
        write_json(
            claim.with_suffix(".result.json"),
            {
                "run_id": output.name,
                "status": read_json(output / "run.json")["status"],
            },
        )
    return output
