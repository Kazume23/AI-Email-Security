import argparse
from pathlib import Path
from time import perf_counter

from ai_email_security.artifacts import (
    bundle_directory,
    read_json,
    sha256_file,
    write_json,
    write_rows,
)
from ai_email_security.config import SETTINGS, project_path
from ai_email_security.evaluation import warning_quality
from ai_email_security.xgboost_artifact import read_bundle
from ai_email_security.xgboost_features import feature_predictions, summarize_features
from prepare_experiment import SPLITS
from train_xgboost import FREEZE_SCHEMA, candidate_parameters, candidate_rank
from training_data import (
    approved_training_manifest,
    assert_training_disjoint,
    load_training_split,
)


def validate_selection(experiment, selection, run, manifest_hash, profile):
    completed = read_json(experiment / "completed.json")
    if (
        selection.get("schema_version") != FREEZE_SCHEMA
        or selection.get("status") != "frozen"
        or selection.get("experiment_id") != run.get("experiment_id")
        or selection.get("dataset_manifest_sha256") != manifest_hash
        or run.get("dataset_manifest_sha256") != manifest_hash
        or selection.get("profile") != profile
        or run.get("profile") != profile
        or run["seed"] not in SETTINGS["experiment"]["seeds"]
        or completed
        != {"models": [selection["selected_model"]], "active_model_changed": False}
    ):
        raise ValueError("Invalid frozen XGBoost experiment")
    candidates = selection["candidates"]
    expected = candidate_parameters(run["training_settings"], run["seed"])
    if [candidate["parameters"] for candidate in candidates] != expected:
        raise ValueError("Frozen XGBoost candidates differ from the training budget")
    for candidate in candidates:
        name = f"depth-{candidate['parameters']['max_depth']}.json"
        if (
            read_json(experiment / name) != candidate
            or warning_quality(candidate["validation"])
            != candidate["validation_quality"]
        ):
            raise ValueError(
                "Frozen XGBoost candidate differs from the validation record"
            )
    selected = min(candidates, key=candidate_rank)
    if selected["parameters"]["max_depth"] != selection["selected_depth"]:
        raise ValueError("Frozen XGBoost selection differs from the validation rule")
    return selected


def evaluate_frozen(experiment, folder, profile=None):
    experiment, folder = Path(experiment).resolve(), Path(folder).resolve()
    if (
        not (experiment / "completed.json").is_file()
        or (experiment / "failed.json").exists()
    ):
        raise ValueError("XGBoost training experiment did not finish")
    selection_path = experiment / "selection.json"
    selection, run = read_json(selection_path), read_json(experiment / "run.json")
    manifest = approved_training_manifest(folder, profile)
    manifest_hash = sha256_file(folder / "manifest.json")
    candidate = validate_selection(experiment, selection, run, manifest_hash, profile)
    model_id = selection["selected_model"]
    directory = bundle_directory(project_path("models") / "xgboost", model_id)
    started = perf_counter()
    model, vectorizer, metadata = read_bundle(
        directory, model_id, selection["metadata_sha256"]
    )
    load_seconds = perf_counter() - started
    policy = manifest.get("policy", {})
    if (
        any(metadata.get(key) != candidate[key] for key in candidate)
        or metadata["experiment_id"] != selection["experiment_id"]
        or metadata["dataset_manifest_sha256"] != manifest_hash
        or metadata["profile"] != profile
        or metadata["model_sha256"] != selection["model_sha256"]
        or metadata["vectorizer_sha256"] != selection["vectorizer_sha256"]
        or metadata["feature_settings"] != run["feature_settings"]
        or metadata["training_split_sha256"] != manifest["splits"]["train"]["sha256"]
        or metadata["training_languages"] != policy.get("languages", ["en"])
        or metadata["training_data_origin"] != policy.get("data_origin", "real")
    ):
        raise ValueError("Frozen XGBoost artifact differs from its selection")
    output = experiment / "final"
    output.mkdir(exist_ok=False)
    write_json(
        output / "run.json",
        {
            "selection_sha256": sha256_file(selection_path),
            "dataset_manifest_sha256": manifest_hash,
            "model_selection_is_frozen": True,
            "selected_model": model_id,
            "profile": profile,
        },
    )
    try:
        parts = {name: load_training_split(folder, manifest, name) for name in SPLITS}
        assert_training_disjoint(parts, manifest)
        result = {
            "status": "completed",
            "model_id": model_id,
            "profile": profile,
            "validation_quality": candidate["validation_quality"],
            "data_origin": metadata["training_data_origin"],
        }
        for name in ("test", "independent"):
            started = perf_counter()
            frame = parts[name]
            features = vectorizer.transform(frame["text"])
            prepared = perf_counter() - started
            rows, _, timing = feature_predictions(model, features, frame)
            result[name] = summarize_features(
                rows,
                metadata["thresholds"],
                {
                    **timing,
                    "preparation_seconds": prepared,
                    "load_seconds": load_seconds,
                },
            )
            write_rows(output / f"{name}.jsonl", rows)
        result["independent_quality"] = warning_quality(result["independent"])
        write_json(output / "summary.json", result)
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Final evaluation:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a frozen XGBoost experiment")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(SETTINGS["corpus_profiles"]))
    args = parser.parse_args()
    evaluate_frozen(args.experiment, args.dataset, args.profile)
