import math
from functools import lru_cache
from time import perf_counter

from .artifacts import artifact_fingerprint, bundle_directory, read_json
from .config import SETTINGS, model_cache_size, project_path
from .evaluation import text_classifier_analysis
from .ollama_client import AnalysisError, EngineUnavailable
from .text_features import mail_text
from .xgboost_artifact import MODEL_FILE, VECTOR_FILE, METADATA_FILE, read_bundle
from .xgboost_features import predict_feature_scores


def selected_bundle():
    selection = SETTINGS["xgboost"]["bundle"]
    if selection == "current":
        return read_json(project_path("models") / "xgboost" / "current.json")["bundle"]
    return selection


@lru_cache(maxsize=model_cache_size("xgboost"))
def _load_bundle(directory, identifier, fingerprint):
    return read_bundle(directory, identifier)


def load_bundle(bundle_id=None):
    try:
        identifier = selected_bundle() if bundle_id is None else bundle_id
        directory = bundle_directory(project_path("models") / "xgboost", identifier)
        fingerprint = artifact_fingerprint(
            directory, (METADATA_FILE, MODEL_FILE, VECTOR_FILE)
        )
        return _load_bundle(directory, identifier, fingerprint)
    except Exception as exc:
        raise EngineUnavailable(
            "Brak zgodnego artefaktu XGBoost.",
            code="xgboost_model_unavailable",
            diagnostics={"error_type": type(exc).__name__},
        ) from exc


def analyze_with_xgboost(mail, bundle_id=None, *, progress=None):
    from .progress import step

    started = perf_counter()
    with step(progress, "xgboost_load"):
        model, vectorizer, metadata = load_bundle(bundle_id)
    loaded = perf_counter()
    with step(progress, "xgboost_classify"):
        return classify_loaded(mail, model, vectorizer, metadata, started, loaded)


def classify_loaded(mail, model, vectorizer, metadata, started, loaded):
    try:
        features = vectorizer.transform([mail_text(mail)])
        prepared = perf_counter()
        scores, counts = predict_feature_scores(model, features)
        score = float(scores[0])
        if not math.isfinite(score):
            raise AnalysisError(
                "Brak znanych cech wiadomości dla XGBoost.", code="xgboost_empty_input"
            )
    except AnalysisError:
        raise
    except Exception as exc:
        raise AnalysisError(
            "Model XGBoost nie ukończył analizy.",
            code="xgboost_inference",
            diagnostics={"error_type": type(exc).__name__},
        ) from exc
    result = text_classifier_analysis(score, metadata["thresholds"], "XGBoost")
    details = {
        "model": metadata["model_id"],
        "model_sha256": metadata["model_sha256"],
        "vectorizer_sha256": metadata["vectorizer_sha256"],
        "architecture": "tfidf_xgboost",
        "experiment_id": metadata["experiment_id"],
        "dataset_id": metadata["dataset_id"],
        "score": score,
        "thresholds": metadata["thresholds"],
        "model_settings": metadata["parameters"],
        "model_versions": {
            "xgboost": metadata["xgboost"],
            "scikit_learn": metadata["scikit_learn"],
        },
        "training_languages": metadata["training_languages"],
        "training_data_origin": metadata["training_data_origin"],
        "research_profile": metadata.get("profile") or "real_en_abc",
        "diagnostics": {
            "known_features": int(counts[0]),
            "feature_count": metadata["feature_count"],
            "load_seconds": loaded - started,
            "preparation_seconds": prepared - loaded,
            "inference_seconds": perf_counter() - prepared,
        },
    }
    return result, details
