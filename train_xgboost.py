import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import xgboost

from ai_email_security.artifacts import identifier, sha256_file, write_json, write_rows
from ai_email_security.config import SETTINGS, project_path
from ai_email_security.evaluation import choose_thresholds, warning_quality
from ai_email_security.experiments import git_state, library_versions
from ai_email_security.tfidf_features import fit_features
from ai_email_security.xgboost_artifact import METADATA_FILE, save_bundle
from ai_email_security.xgboost_features import feature_predictions, summarize_features
from training_data import (
    approved_training_manifest,
    assert_training_disjoint,
    load_training_split,
)
from prepare_development import DEVELOPMENT_PROFILE, development_manifest

FREEZE_SCHEMA = "xgboost-experiment-v1"


def candidate_parameters(settings, seed):
    depths = settings["max_depths"]
    if (
        not isinstance(depths, list)
        or not 1 <= len(depths) <= 3
        or len(set(depths)) != len(depths)
        or any(type(depth) is not int or not 1 <= depth <= 8 for depth in depths)
    ):
        raise ValueError("Invalid bounded XGBoost depth candidates")
    if (
        not 1 <= settings["n_estimators"] <= 300
        or not 0 < settings["learning_rate"] <= 1
        or not 1 <= settings["cpu_threads"] <= 8
    ):
        raise ValueError("Invalid bounded XGBoost training settings")
    return [
        {
            "max_depth": depth,
            "n_estimators": settings["n_estimators"],
            "learning_rate": settings["learning_rate"],
            "random_state": seed,
            "n_jobs": settings["cpu_threads"],
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "device": "cpu",
            "verbosity": 0,
        }
        for depth in depths
    ]


def candidate_rank(record):
    report = record["validation"]
    return (
        report["analysis_errors"],
        record["validation_quality"]["loss"],
        -report["warnings"]["recall"],
        record["parameters"]["max_depth"],
    )


def fit_candidates(
    training, validation, train_matrix, validation_matrix, settings, seed, output
):
    if np.any(train_matrix.getnnz(axis=1) == 0):
        raise ValueError("Training contains messages without known TF-IDF features")
    candidates = []
    chosen_model, chosen = None, None
    labels = validation["label"].to_numpy(dtype=int)
    for parameters in candidate_parameters(settings, seed):
        started = perf_counter()
        model = xgboost.XGBClassifier(**parameters)
        model.fit(train_matrix, training["label"].to_numpy(dtype=int))
        training_seconds = perf_counter() - started
        rows, scores, timing = feature_predictions(model, validation_matrix, validation)
        valid = np.isfinite(scores)
        if set(labels[valid]) != {0, 1}:
            raise ValueError("Validation requires analysable examples of both classes")
        thresholds = choose_thresholds(
            labels[valid], scores[valid], SETTINGS["training"]["threshold_steps"]
        )
        report = summarize_features(rows, thresholds, timing)
        record = {
            "parameters": parameters,
            "thresholds": thresholds,
            "validation": report,
            "validation_quality": warning_quality(report),
            "training_seconds": training_seconds,
        }
        depth = parameters["max_depth"]
        write_rows(output / f"depth-{depth}-validation.jsonl", rows)
        write_json(output / f"depth-{depth}.json", record)
        candidates.append(record)
        if chosen is None or candidate_rank(record) < candidate_rank(chosen):
            chosen_model, chosen = model, record
    return chosen_model, chosen, candidates


def run_training(folder, seed, profile=None, *, development=False):
    if seed not in SETTINGS["experiment"]["seeds"]:
        raise ValueError("Select a preregistered seed")
    folder = Path(folder).resolve()
    if development and profile is not None:
        raise ValueError("Development training cannot use a research profile")
    if development:
        profile = DEVELOPMENT_PROFILE
    manifest = (
        development_manifest(folder)
        if development
        else approved_training_manifest(folder, profile)
    )
    training, validation = (
        load_training_split(folder, manifest, name) for name in ("train", "validation")
    )
    assert_training_disjoint({"train": training, "validation": validation}, manifest)
    manifest_hash = sha256_file(folder / "manifest.json")
    settings = SETTINGS["xgboost"]
    experiment_id = identifier()
    output = project_path("reports") / "xgboost" / experiment_id
    output.mkdir(parents=True, exist_ok=False)
    code = git_state()
    write_json(
        output / "run.json",
        {
            "experiment_id": experiment_id,
            "dataset_manifest_sha256": manifest_hash,
            "profile": profile,
            **({"purpose": "development_only"} if development else {}),
            "seed": seed,
            "feature_settings": settings["features"],
            "training_settings": settings["training"],
            "threshold_steps": SETTINGS["training"]["threshold_steps"],
            "code": code,
            "libraries": library_versions(),
        },
    )
    try:
        started = perf_counter()
        vectorizer, train_matrix, validation_matrix = fit_features(
            training["text"], validation["text"], settings["features"]
        )
        features_seconds = perf_counter() - started
        model, chosen, candidates = fit_candidates(
            training,
            validation,
            train_matrix,
            validation_matrix,
            settings["training"],
            seed,
            output,
        )
        model_id = identifier()
        policy = manifest.get("policy", {})
        metadata = {
            **chosen,
            "model_id": model_id,
            "experiment_id": experiment_id,
            "dataset_id": manifest["source_sha256"],
            "dataset_manifest_sha256": manifest_hash,
            "training_split_sha256": manifest["splits"]["train"]["sha256"],
            "profile": profile,
            "training_languages": policy.get("languages", ["en"]),
            "training_data_origin": policy.get("data_origin", "real"),
            **({"purpose": "development_only"} if development else {}),
            "feature_settings": settings["features"],
            "feature_fit_seconds": features_seconds,
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "libraries": library_versions(),
            "code": code,
        }
        models = project_path("models") / "xgboost"
        saved = save_bundle(
            models,
            model,
            vectorizer,
            settings["features"],
            metadata,
            validation["text"].head(5).tolist(),
        )
        write_json(
            output
            / ("development-selection.json" if development else "selection.json"),
            {
                "schema_version": "xgboost-development-v1"
                if development
                else FREEZE_SCHEMA,
                "status": "development_only" if development else "frozen",
                "experiment_id": experiment_id,
                "dataset_manifest_sha256": manifest_hash,
                "profile": profile,
                "selected_model": model_id,
                "metadata_sha256": sha256_file(models / model_id / METADATA_FILE),
                "model_sha256": saved["model_sha256"],
                "vectorizer_sha256": saved["vectorizer_sha256"],
                "candidates": candidates,
                "selected_depth": chosen["parameters"]["max_depth"],
                "frozen_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        write_json(
            output / "completed.json",
            {"models": [model_id], "active_model_changed": False},
        )
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Experiment:", output)
    print("Active models unchanged.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train XGBoost on a research or explicit development-only corpus"
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--seed", required=True, type=int, choices=SETTINGS["experiment"]["seeds"]
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=tuple(SETTINGS["corpus_profiles"]))
    mode.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run_training(args.dataset, args.seed, args.profile, development=args.development)
