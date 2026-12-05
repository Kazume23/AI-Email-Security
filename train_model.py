import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from ai_email_security.config import SETTINGS, project_path
from ai_email_security.artifacts import identifier, write_json, write_rows
from ai_email_security.evaluation import choose_thresholds, warning_quality
from ai_email_security.experiment_metrics import constrained_thresholds
from ai_email_security.experiments import git_state, library_versions
from ai_email_security.keras_client import load_bundle, predict_scores
from ai_email_security.keras_evaluation import (
    collect_predictions,
    select_candidate,
    summarize_predictions,
)
from ai_email_security.model_layers import (
    architecture_of,
    build_classifier,
    text_vectorizer,
)
from ai_email_security.text_features import PREPROCESSING_VERSION
from prepare_experiment import (
    approved_manifest,
    assert_disjoint,
    load_split,
    sha256_file,
)
from prepare_corpus import (
    approved_profile_manifest,
    assert_profile_disjoint,
    load_profile_split,
)
from prepare_development import (
    DEVELOPMENT_PROFILE,
    development_manifest,
    load_development_split,
)


ARCHITECTURES = ("average", "conv1d")
FREEZE_SCHEMA = "keras-abc-v1"
PROFILE_FREEZE_SCHEMA = "keras-profile-v1"


def dataset(frame, batch_size, shuffle=False, seed=None):
    data = tf.data.Dataset.from_tensor_slices(
        (frame["text"].tolist(), frame["label"].to_numpy(dtype="float32"))
    )
    if shuffle:
        data = data.shuffle(
            len(frame), seed=SETTINGS["training"]["seed"] if seed is None else seed
        )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return data.batch(batch_size).with_options(options).prefetch(1)


def fit_vocabulary(training, settings, sequence_lengths, target_coverage):
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=settings["max_tokens"], output_sequence_length=None, ragged=True
    )
    texts = dataset(training, settings["batch_size"]).map(lambda text, label: text)
    vectorizer.adapt(texts)
    lengths = np.concatenate(
        [vectorizer(batch).row_lengths().numpy() for batch in texts]
    )
    if not len(lengths) or np.any(lengths == 0):
        raise ValueError("Training contains empty token sequences")
    coverage = {str(size): float(np.mean(lengths <= size)) for size in sequence_lengths}
    length = next(
        (size for size in sequence_lengths if coverage[str(size)] >= target_coverage),
        sequence_lengths[-1],
    )
    vocabulary = vectorizer.get_vocabulary()
    return {
        "vocabulary": vocabulary,
        "vocabulary_sha256": vocabulary_hash(vocabulary),
        "sequence_length": length,
        "coverage": coverage,
        "selected_coverage": coverage[str(length)],
    }


def vocabulary_hash(vocabulary):
    return hashlib.sha256(
        json.dumps(vocabulary, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def fit_classifier(
    training, validation, architecture, seed, settings, features, verbose=2
):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=settings["max_tokens"],
        output_sequence_length=features["sequence_length"],
        vocabulary=features["vocabulary"],
    )
    model = build_classifier(vectorizer, architecture, settings)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(settings["learning_rate"]),
        loss="binary_crossentropy",
    )
    started = perf_counter()
    history = model.fit(
        dataset(training, settings["batch_size"], shuffle=True, seed=seed),
        validation_data=dataset(validation, settings["batch_size"]),
        epochs=settings["epochs"],
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=settings["patience"],
                restore_best_weights=True,
            )
        ],
        verbose=verbose,
    ).history
    if not all(np.isfinite(values).all() for values in history.values()):
        raise ValueError("Nonfinite training history")
    return model, history, perf_counter() - started


def save_candidate(model, metadata, sample_texts, folder):
    bundle = folder / metadata["model_id"]
    bundle.mkdir(parents=True, exist_ok=False)
    target = bundle / "model.keras"
    model.save(target)
    restored = tf.keras.models.load_model(target, compile=False, safe_mode=True)
    np.testing.assert_allclose(
        predict_scores(model, sample_texts),
        predict_scores(restored, sample_texts),
        atol=1e-6,
    )
    if (
        vocabulary_hash(text_vectorizer(restored).get_vocabulary())
        != metadata["vocabulary_sha256"]
    ):
        raise ValueError("Serialized vocabulary differs from frozen vocabulary")
    metadata["model_sha256"] = sha256_file(target)
    write_json(bundle / "metadata.json", metadata)
    return metadata


def validation_record(model, metadata, validation):
    rows, timing = collect_predictions(
        model, validation, metadata["settings"]["batch_size"]
    )
    report = summarize_predictions(rows, metadata["thresholds"], timing)
    return rows, {**metadata, "validation": report}


def train_candidate(
    training,
    validation,
    architecture,
    seed,
    settings,
    features,
    common,
    recall_floor,
    output,
):
    model, history, training_seconds = fit_classifier(
        training, validation, architecture, seed, settings, features
    )
    rows, timing = collect_predictions(model, validation, settings["batch_size"])
    if any(row["status"] != "success" for row in rows):
        write_rows(output / f"{architecture}-{seed}-validation.jsonl", rows)
        raise ValueError("Candidate validation contains unsuccessful analyses")
    labels = [row["label"] for row in rows]
    scores = [row["score"] for row in rows]
    thresholds = (
        choose_thresholds(labels, scores, settings["threshold_steps"])
        if recall_floor is None
        else constrained_thresholds(labels, scores, recall_floor)
    )
    metadata = {
        **common,
        "model_id": identifier(),
        "architecture": architecture,
        "thresholds": thresholds,
        "settings": {
            **settings,
            "seed": seed,
            "sequence_length": features["sequence_length"],
        },
        "training_seconds": training_seconds,
        "validation": summarize_predictions(rows, thresholds, timing),
        "history": history,
    }
    write_rows(output / f"{architecture}-{seed}-validation.jsonl", rows)
    return save_candidate(
        model, metadata, validation["text"].head(5).tolist(), project_path("models")
    )


def frozen_model(metadata):
    return {
        "model_id": metadata["model_id"],
        "model_sha256": metadata["model_sha256"],
        "architecture": metadata["architecture"],
        "thresholds": metadata["thresholds"],
        "settings": metadata["settings"],
        "vocabulary_sha256": metadata.get("vocabulary_sha256"),
        "training_seconds": metadata.get("training_seconds"),
        "validation": metadata["validation"],
    }


def validate_training_settings(policy, settings):
    if (
        policy["seeds"] != [42, 43, 44]
        or policy["sequence_lengths"] != [512, 1024, 2048]
        or policy["length_coverage"] != 0.95
    ):
        raise ValueError(
            "Training configuration differs from the preregistered protocol"
        )
    if not 1 <= settings["epochs"] <= 20 or settings["patience"] != 3:
        raise ValueError("Invalid training budget")


def common_metadata(experiment_id, manifest, manifest_hash, features, code):
    policy = manifest.get("policy", {})
    return {
        "experiment_id": experiment_id,
        "preprocessing": PREPROCESSING_VERSION,
        "dataset_id": manifest["source_sha256"],
        "dataset_manifest_sha256": manifest_hash,
        "training_split_sha256": manifest["splits"]["train"]["sha256"],
        "manifest": manifest,
        "training_languages": policy.get("languages", ["en"]),
        "training_data_origin": policy.get("data_origin", "real"),
        "profile": manifest.get("profile", "real_en_abc"),
        "vocabulary_sha256": features["vocabulary_sha256"],
        "length_coverage": features["coverage"],
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "code_commit": code["commit"],
        "code_dirty": code["dirty"],
        "code_diff_sha256": code["diff_sha256"],
    }


def run_training(folder, architecture, seed=None):
    policy, settings = SETTINGS["experiment"], SETTINGS["training"]
    if architecture not in (*ARCHITECTURES, "abc"):
        raise ValueError("Unknown training architecture")
    if (architecture == "abc" and seed is not None) or (
        architecture != "abc" and seed not in policy["seeds"]
    ):
        raise ValueError(
            "ABC uses all seeds; a single architecture requires an explicit preregistered seed"
        )
    validate_training_settings(policy, settings)
    folder = Path(folder).resolve()
    manifest = approved_manifest(folder)
    training, validation = (
        load_split(folder, manifest, name) for name in ("train", "validation")
    )
    assert_disjoint({"train": training, "validation": validation})
    manifest_hash = sha256_file(folder / "manifest.json")
    tf.config.threading.set_intra_op_parallelism_threads(settings["cpu_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(2)
    experiment_id = identifier()
    output = project_path("reports") / "keras" / experiment_id
    output.mkdir(parents=True, exist_ok=False)
    code = git_state()
    write_json(
        output / "run.json",
        {
            "experiment_id": experiment_id,
            "dataset_manifest_sha256": manifest_hash,
            "architecture": architecture,
            "seed": seed,
            "policy": policy,
            "settings": settings,
            "code": code,
            "libraries": library_versions(),
        },
    )
    try:
        baseline_model, baseline = load_bundle(policy["baseline_id"])
        if (
            baseline["model_sha256"] != policy["baseline_sha256"]
            or architecture_of(baseline_model) != "average"
        ):
            raise ValueError("Historical reference is not the frozen A artifact")
        baseline_rows, baseline = validation_record(
            baseline_model, {**baseline, "architecture": "average"}, validation
        )
        write_rows(output / "A-validation.jsonl", baseline_rows)
        write_json(output / "A-validation.json", frozen_model(baseline))
        if baseline["validation"]["coverage"] != 1:
            raise ValueError("Baseline validation contains unsuccessful analyses")
        recall_floor = baseline["validation"]["warnings"]["recall"]
        features = fit_vocabulary(
            training, settings, policy["sequence_lengths"], policy["length_coverage"]
        )
        write_json(
            output / "features.json",
            {key: value for key, value in features.items() if key != "vocabulary"},
        )
        common = common_metadata(experiment_id, manifest, manifest_hash, features, code)
        combinations = (
            [(name, value) for name in ARCHITECTURES for value in policy["seeds"]]
            if architecture == "abc"
            else [(architecture, seed)]
        )
        runs = []
        for name, value in combinations:
            metadata = train_candidate(
                training,
                validation,
                name,
                value,
                settings,
                features,
                common,
                recall_floor,
                output,
            )
            runs.append(metadata)
            write_json(output / f"{name}-{value}.json", frozen_model(metadata))
        if architecture == "abc":
            selection = select_candidate(baseline, runs, policy["seeds"])
            write_json(
                output / "selection.json",
                {
                    "schema_version": FREEZE_SCHEMA,
                    "status": "frozen",
                    "experiment_id": experiment_id,
                    "dataset_manifest_sha256": manifest_hash,
                    "baseline_id": baseline["model_id"],
                    "models": [
                        frozen_model(metadata) for metadata in [baseline, *runs]
                    ],
                    **selection,
                    "frozen_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        write_json(
            output / "completed.json",
            {
                "models": [run["model_id"] for run in runs],
                "active_model_changed": False,
            },
        )
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Experiment:", output)
    print("Active model unchanged.")
    return output


def run_profile_training(folder, profile, architecture, seed, *, development=False):
    policy, settings = SETTINGS["experiment"], SETTINGS["training"]
    validate_training_settings(policy, settings)
    if architecture not in ARCHITECTURES or seed not in policy["seeds"]:
        raise ValueError(
            "Additional profiles require a single architecture and preregistered seed"
        )
    folder = Path(folder).resolve()
    if development and profile != DEVELOPMENT_PROFILE:
        raise ValueError(
            "Development training requires the separate development corpus"
        )
    manifest = (
        development_manifest(folder)
        if development
        else approved_profile_manifest(folder, profile)
    )
    read_split = load_development_split if development else load_profile_split
    training, validation = (
        read_split(folder, manifest, name) for name in ("train", "validation")
    )
    assert_profile_disjoint({"train": training, "validation": validation})
    manifest_hash = sha256_file(folder / "manifest.json")
    tf.config.threading.set_intra_op_parallelism_threads(settings["cpu_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(2)
    experiment_id = identifier()
    output = project_path("reports") / "keras" / experiment_id
    output.mkdir(parents=True, exist_ok=False)
    code = git_state()
    write_json(
        output / "run.json",
        {
            "experiment_id": experiment_id,
            "dataset_manifest_sha256": manifest_hash,
            "architecture": architecture,
            "seed": seed,
            "profile": profile,
            **({"purpose": "development_only"} if development else {}),
            "policy": manifest["policy"],
            "settings": settings,
            "code": code,
            "libraries": library_versions(),
        },
    )
    try:
        features = fit_vocabulary(
            training, settings, policy["sequence_lengths"], policy["length_coverage"]
        )
        write_json(
            output / "features.json",
            {key: value for key, value in features.items() if key != "vocabulary"},
        )
        common = common_metadata(experiment_id, manifest, manifest_hash, features, code)
        metadata = train_candidate(
            training,
            validation,
            architecture,
            seed,
            settings,
            features,
            common,
            None,
            output,
        )
        frozen = frozen_model(metadata)
        write_json(output / f"{architecture}-{seed}.json", frozen)
        write_json(
            output
            / (
                "development-selection.json"
                if development
                else "profile-selection.json"
            ),
            {
                "schema_version": "keras-development-v1"
                if development
                else PROFILE_FREEZE_SCHEMA,
                "status": "development_only" if development else "frozen",
                "experiment_id": experiment_id,
                "profile": profile,
                "dataset_manifest_sha256": manifest_hash,
                "model": frozen,
                "validation_quality": warning_quality(frozen["validation"]),
                "frozen_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        write_json(
            output / "completed.json",
            {"models": [frozen["model_id"]], "active_model_changed": False},
        )
    except Exception as exc:
        write_json(output / "failed.json", {"error_code": type(exc).__name__})
        raise
    print("Experiment:", output)
    print("Active model unchanged.")
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Train research or explicit development-only Keras models without activation"
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--architecture", required=True, choices=(*ARCHITECTURES, "abc")
    )
    parser.add_argument("--seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=tuple(SETTINGS["corpus_profiles"]))
    mode.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.profile or args.development:
        run_profile_training(
            args.dataset,
            args.profile or DEVELOPMENT_PROFILE,
            args.architecture,
            args.seed,
            development=args.development,
        )
    else:
        run_training(args.dataset, args.architecture, args.seed)


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]])
        )
    main()
