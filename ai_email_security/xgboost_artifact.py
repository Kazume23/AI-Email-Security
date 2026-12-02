from pathlib import Path

import numpy as np

from .artifacts import sha256_file, read_json, write_json
from .config import SETTINGS
from .text_features import PREPROCESSING_VERSION
from .tfidf_features import restore_vectorizer, vectorizer_state
from .xgboost_features import predict_feature_scores

MODEL_SCHEMA = "xgboost-model-v1"
MODEL_FILE = "model.ubj"
VECTOR_FILE = "vectorizer.json"
METADATA_FILE = "metadata.json"


def bundle_directory(folder, identifier):
    folder = Path(folder).resolve()
    if (
        not isinstance(identifier, str)
        or not identifier
        or Path(identifier).name != identifier
        or any(separator in identifier for separator in ("/", "\\", ":"))
    ):
        raise ValueError("Invalid XGBoost model bundle ID")
    directory = (folder / identifier).resolve()
    if directory.parent != folder:
        raise ValueError("Invalid XGBoost model bundle path")
    return directory


def limited_file(directory, name, maximum):
    path = directory / name
    if (
        path.resolve().parent != directory
        or not path.is_file()
        or path.stat().st_size > maximum
    ):
        raise ValueError("Invalid XGBoost artifact file")
    return path


def read_bundle(directory, identifier, expected_hash=None):
    options = SETTINGS["xgboost"]
    metadata_file = limited_file(directory, METADATA_FILE, options["metadata_bytes"])
    if expected_hash is not None and sha256_file(metadata_file) != expected_hash:
        raise ValueError("Frozen XGBoost metadata checksum mismatch")
    metadata = read_json(metadata_file)
    if metadata.get("model_id") != identifier:
        raise ValueError("XGBoost model ID mismatch")
    model, vectorizer = load_artifacts(directory, metadata)
    return model, vectorizer, metadata


def load_artifacts(directory, metadata):
    import sklearn
    import xgboost

    options = SETTINGS["xgboost"]
    if (
        metadata.get("schema_version") != MODEL_SCHEMA
        or metadata.get("preprocessing") != PREPROCESSING_VERSION
        or metadata.get("engine") != "xgboost"
        or metadata.get("xgboost") != xgboost.__version__
        or metadata.get("scikit_learn") != sklearn.__version__
    ):
        raise ValueError("Incompatible XGBoost artifact or library versions")
    thresholds = metadata["thresholds"]
    if (
        set(thresholds) != {"low", "high"}
        or not 0 <= thresholds["low"] < thresholds["high"] <= 1
    ):
        raise ValueError("Invalid XGBoost classification thresholds")
    model_file = limited_file(directory, MODEL_FILE, options["artifact_bytes"])
    vector_file = limited_file(directory, VECTOR_FILE, options["vectorizer_bytes"])
    if (
        sha256_file(model_file) != metadata["model_sha256"]
        or sha256_file(vector_file) != metadata["vectorizer_sha256"]
    ):
        raise ValueError("XGBoost artifact checksum mismatch")
    vectorizer = restore_vectorizer(read_json(vector_file))
    model = xgboost.XGBClassifier()
    model.load_model(model_file)
    if (
        model.get_booster().num_features() != len(vectorizer.idf_)
        or len(vectorizer.idf_) != metadata["feature_count"]
        or model.classes_.tolist() != [0, 1]
    ):
        raise ValueError("Incompatible XGBoost model feature space")
    return model, vectorizer


def save_bundle(folder, model, vectorizer, feature_settings, metadata, sample_texts):
    directory = bundle_directory(folder, metadata["model_id"])
    directory.mkdir(parents=True, exist_ok=False)
    model_path = directory / MODEL_FILE
    vector_path = directory / VECTOR_FILE
    model.save_model(model_path)
    write_json(vector_path, vectorizer_state(vectorizer, feature_settings))
    metadata = {
        **metadata,
        "schema_version": MODEL_SCHEMA,
        "engine": "xgboost",
        "preprocessing": PREPROCESSING_VERSION,
        "model_sha256": sha256_file(model_path),
        "vectorizer_sha256": sha256_file(vector_path),
        "feature_count": len(vectorizer.idf_),
    }
    restored, restored_vectorizer = load_artifacts(directory, metadata)
    original, _ = predict_feature_scores(model, vectorizer.transform(sample_texts))
    recovered, _ = predict_feature_scores(
        restored, restored_vectorizer.transform(sample_texts)
    )
    np.testing.assert_allclose(original, recovered, atol=1e-6, equal_nan=True)
    write_json(directory / METADATA_FILE, metadata)
    return metadata
