import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from ai_email_security.config import SETTINGS, project_path
from ai_email_security.corpus_profiles import PROFILE_SCHEMA
from prepare_development import DEVELOPMENT_SCHEMA
from ai_email_security.evaluation import evaluate_scores, warning_quality
from ai_email_security.keras_client import load_bundle
from ai_email_security.keras_evaluation import (
    collect_predictions,
    family_metrics,
    select_candidate,
    summarize_predictions,
)
from ai_email_security.model_layers import architecture_of, text_vectorizer
from prepare_corpus import (
    approved_profile_manifest,
    assert_profile_disjoint,
    load_profile_split,
)
from prepare_experiment import (
    SCHEMA,
    SPLITS,
    approved_manifest,
    assert_disjoint,
    load_split,
    read_json,
    sha256_file,
    verify_file,
)
from train_model import (
    ARCHITECTURES,
    FREEZE_SCHEMA,
    PROFILE_FREEZE_SCHEMA,
    dataset,
    identifier,
    vocabulary_hash,
    write_json,
    write_rows,
)


def validate_freeze(selection, manifest_hash):
    policy = SETTINGS["experiment"]
    if (
        selection.get("schema_version") != FREEZE_SCHEMA
        or selection.get("status") != "frozen"
        or selection.get("dataset_manifest_sha256") != manifest_hash
        or selection.get("baseline_id") != policy["baseline_id"]
    ):
        raise ValueError("A frozen A/B/C selection on the specified corpus is required")
    models = selection["models"]
    reference = [
        model for model in models if model["model_id"] == policy["baseline_id"]
    ]
    experimental = [
        model for model in models if model["model_id"] != policy["baseline_id"]
    ]
    expected = {(arch, seed) for arch in ARCHITECTURES for seed in policy["seeds"]}
    actual = {
        (model["architecture"], model["settings"]["seed"]) for model in experimental
    }
    if (
        len(reference) != 1
        or reference[0]["model_sha256"] != policy["baseline_sha256"]
        or reference[0]["architecture"] != "average"
        or len(experimental) != len(expected)
        or actual != expected
        or len({model["model_id"] for model in models}) != len(models)
        or selection["selected_model"] not in {model["model_id"] for model in models}
        or len({model.get("vocabulary_sha256") for model in experimental}) != 1
        or any(not model.get("vocabulary_sha256") for model in experimental)
        or len({model["settings"]["sequence_length"] for model in experimental}) != 1
    ):
        raise ValueError("Incomplete or inconsistent frozen model set")
    expected_selection = select_candidate(reference[0], experimental, policy["seeds"])
    if any(selection.get(key) != value for key, value in expected_selection.items()):
        raise ValueError("Frozen selection differs from the validation protocol")
    return models


def load_frozen_model(frozen, baseline_id, manifest_hash, experiment_id):
    started = perf_counter()
    model, metadata = load_bundle(
        frozen["model_id"], expected_hash=frozen["model_sha256"]
    )
    loaded = perf_counter() - started
    if (
        metadata["model_sha256"] != frozen["model_sha256"]
        or metadata["thresholds"] != frozen["thresholds"]
        or metadata["settings"] != frozen["settings"]
        or architecture_of(model) != frozen["architecture"]
    ):
        raise ValueError("Model or thresholds changed after freezing")
    if frozen["model_id"] != baseline_id and (
        metadata["dataset_manifest_sha256"] != manifest_hash
        or metadata["experiment_id"] != experiment_id
        or metadata["validation"] != frozen["validation"]
        or vocabulary_hash(text_vectorizer(model).get_vocabulary())
        != frozen["vocabulary_sha256"]
    ):
        raise ValueError("Model does not match the frozen experimental corpus")
    return frozen, model, metadata, loaded


def verify_training_records(experiment, selection, models, manifest_hash):
    run = read_json(experiment / "run.json")
    completed = read_json(experiment / "completed.json")
    if (
        run["experiment_id"] != selection["experiment_id"]
        or run["dataset_manifest_sha256"] != manifest_hash
        or run["architecture"] != "abc"
        or run["seed"] is not None
        or run["policy"] != SETTINGS["experiment"]
        or completed["active_model_changed"] is not False
        or set(completed["models"])
        != {
            model["model_id"]
            for model in models
            if model["model_id"] != selection["baseline_id"]
        }
    ):
        raise ValueError("Inconsistent training run records")
    for model in models:
        if model["model_id"] == selection["baseline_id"]:
            name = "A-validation.json"
        else:
            settings = model["settings"]
            expected = {
                **run["settings"],
                "seed": settings["seed"],
                "sequence_length": settings["sequence_length"],
            }
            if settings != expected:
                raise ValueError("Model settings differ from the recorded training run")
            name = f"{model['architecture']}-{settings['seed']}.json"
        if read_json(experiment / name) != model:
            raise ValueError("Frozen model differs from its validation record")


def evaluate_frozen(experiment, folder):
    experiment, folder = Path(experiment).resolve(), Path(folder).resolve()
    selection_path = experiment / "selection.json"
    selection = read_json(selection_path)
    if (
        not (experiment / "completed.json").is_file()
        or (experiment / "failed.json").exists()
    ):
        raise ValueError("Training experiment did not finish")
    manifest = approved_manifest(folder)
    manifest_hash = sha256_file(folder / "manifest.json")
    models = validate_freeze(selection, manifest_hash)
    verify_training_records(experiment, selection, models, manifest_hash)
    output = experiment / "final"
    output.mkdir(exist_ok=False)
    write_json(
        output / "run.json",
        {
            "selection_sha256": sha256_file(selection_path),
            "dataset_manifest_sha256": manifest_hash,
            "selected_model": selection["selected_model"],
            "model_selection_is_frozen": True,
        },
    )
    try:
        verified = [
            load_frozen_model(
                frozen,
                selection["baseline_id"],
                manifest_hash,
                selection["experiment_id"],
            )
            for frozen in models
        ]
        parts = {name: load_split(folder, manifest, name) for name in SPLITS}
        assert_disjoint(parts)
        results = [evaluate_artifact(entry, parts, output) for entry in verified]
        families = {
            architecture: {
                name: family_metrics(
                    [
                        run
                        for run in results
                        if run["architecture"] == architecture
                        and run["model_id"] != selection["baseline_id"]
                    ],
                    name,
                )
                for name in ("test", "independent")
            }
            for architecture in ARCHITECTURES
        }
        write_json(
            output / "summary.json",
            {
                "selected_model": selection["selected_model"],
                "models": results,
                "families": families,
                "status": "completed",
            },
        )
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Final evaluation:", output)
    return output


def evaluate_artifact(verified, parts, output):
    frozen, model, metadata, loaded = verified
    result = {
        "model_id": frozen["model_id"],
        "architecture": frozen["architecture"],
        "seed": frozen["settings"]["seed"],
        "training_seconds": frozen.get("training_seconds"),
    }
    for name in ("test", "independent"):
        rows, timing = collect_predictions(
            model, parts[name], metadata["settings"]["batch_size"]
        )
        result[name] = summarize_predictions(
            rows, frozen["thresholds"], {**timing, "load_seconds": loaded}
        )
        write_rows(output / f"{frozen['model_id']}-{name}.jsonl", rows)
    write_json(output / f"{frozen['model_id']}.json", result)
    return result


def evaluate_profile(experiment, folder, profile):
    experiment, folder = Path(experiment).resolve(), Path(folder).resolve()
    if (
        not (experiment / "completed.json").is_file()
        or (experiment / "failed.json").exists()
    ):
        raise ValueError("Training experiment did not finish")
    selection_path = experiment / "profile-selection.json"
    selection = read_json(selection_path)
    run = read_json(experiment / "run.json")
    completed = read_json(experiment / "completed.json")
    manifest = approved_profile_manifest(folder, profile)
    manifest_hash = sha256_file(folder / "manifest.json")
    frozen = selection["model"]
    settings = frozen["settings"]
    expected_settings = {
        **run["settings"],
        "seed": run["seed"],
        "sequence_length": settings["sequence_length"],
    }
    if (
        selection.get("schema_version") != PROFILE_FREEZE_SCHEMA
        or selection.get("status") != "frozen"
        or selection.get("profile") != profile
        or run.get("profile") != profile
        or selection.get("experiment_id") != run.get("experiment_id")
        or selection.get("dataset_manifest_sha256") != manifest_hash
        or run.get("dataset_manifest_sha256") != manifest_hash
        or run["policy"] != manifest["policy"]
        or run["architecture"] != frozen["architecture"]
        or run["architecture"] not in ARCHITECTURES
        or run["seed"] not in SETTINGS["experiment"]["seeds"]
        or settings != expected_settings
        or completed != {"models": [frozen["model_id"]], "active_model_changed": False}
        or selection["validation_quality"] != warning_quality(frozen["validation"])
        or read_json(experiment / f"{run['architecture']}-{run['seed']}.json") != frozen
    ):
        raise ValueError("Invalid frozen profile experiment")
    verified = load_frozen_model(
        frozen, None, manifest_hash, selection["experiment_id"]
    )
    metadata = verified[2]
    if (
        metadata.get("profile") != profile
        or metadata.get("training_languages") != manifest["policy"]["languages"]
        or metadata.get("training_data_origin") != manifest["policy"]["data_origin"]
    ):
        raise ValueError("Frozen model provenance does not match the research profile")
    output = experiment / "final"
    output.mkdir(exist_ok=False)
    write_json(
        output / "run.json",
        {
            "selection_sha256": sha256_file(selection_path),
            "dataset_manifest_sha256": manifest_hash,
            "profile": profile,
            "selected_model": frozen["model_id"],
            "model_selection_is_frozen": True,
        },
    )
    try:
        parts = {name: load_profile_split(folder, manifest, name) for name in SPLITS}
        assert_profile_disjoint(parts)
        result = evaluate_artifact(verified, parts, output)
        write_json(
            output / "summary.json",
            {
                "status": "completed",
                "profile": profile,
                "data_origin": manifest["policy"]["data_origin"],
                "selected_model": frozen["model_id"],
                "models": [result],
                "validation_quality": selection["validation_quality"],
                "independent_quality": warning_quality(result["independent"]),
            },
        )
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Final evaluation:", output)
    return output


def evaluate_historical(bundle_id=None):
    model, metadata = load_bundle(bundle_id)
    if metadata["manifest"].get("schema_version") == DEVELOPMENT_SCHEMA:
        raise ValueError("Development-only artifacts have no final test")
    if metadata["manifest"].get("schema_version") in (SCHEMA, PROFILE_SCHEMA):
        raise ValueError("Experimental final test requires a frozen selection")
    path = project_path("data") / "test.jsonl"
    verify_file(path, metadata["manifest"]["splits"]["test"]["sha256"])
    frame = pd.read_json(path, lines=True)
    scores = model.predict(
        dataset(frame, metadata["settings"]["batch_size"]), verbose=0
    ).ravel()
    report = {
        "model_id": metadata["model_id"],
        "dataset_id": metadata["dataset_id"],
        "thresholds": metadata["thresholds"],
        "scope": "historical_within_corpus",
        **evaluate_scores(frame["label"], scores, metadata["thresholds"]),
    }
    folder = project_path("reports")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(
        folder / f"{metadata['model_id']}-{identifier()}-historical-test.json", report
    )
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen experimental models or historical artifacts"
    )
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--bundle")
    parser.add_argument("--profile", choices=tuple(SETTINGS["corpus_profiles"]))
    args = parser.parse_args()
    if args.experiment or args.dataset:
        if not args.experiment or not args.dataset or args.bundle:
            parser.error(
                "--experiment and --dataset must be supplied together, without --bundle"
            )
        if args.profile:
            evaluate_profile(args.experiment, args.dataset, args.profile)
        else:
            evaluate_frozen(args.experiment, args.dataset)
    else:
        if args.profile:
            parser.error("--profile requires --experiment and --dataset")
        evaluate_historical(args.bundle)


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]])
        )
    main()
