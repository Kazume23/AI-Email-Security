import json
import math
import numpy as np
from time import perf_counter
from functools import lru_cache
from .config import SETTINGS, model_cache_size, project_path
from .artifacts import artifact_fingerprint, bundle_directory, sha256_file
from .evaluation import text_classifier_analysis
from .ollama_client import AnalysisError, EngineUnavailable
from .text_features import PREPROCESSING_VERSION, mail_text


def selected_bundle():
    selection = SETTINGS.get("keras", {}).get("bundle", "current")
    if selection == "current":
        pointer = project_path("models") / "current.json"
        return json.loads(pointer.read_text(encoding="utf-8"))["bundle"]
    return selection


def load_bundle(bundle_id=None, *, expected_hash=None):
    try:
        identifier = selected_bundle() if bundle_id is None else bundle_id
        folder = project_path("models").resolve()
        bundle = bundle_directory(folder, identifier)
        fingerprint = artifact_fingerprint(bundle, ("metadata.json", "model.keras"))
        if expected_hash is not None:
            if sha256_file(bundle / "model.keras") != expected_hash:
                raise ValueError("Frozen model checksum mismatch")
        return _load_bundle(folder, identifier, fingerprint)
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise EngineUnavailable(
            "Nie można wczytać modelu Keras. Sprawdź pliki modelu i uruchom aplikację przez run_demo.py (UTF-8). Ponowny trening nie musi być potrzebny.",
            code="keras_model_unavailable",
        ) from exc


@lru_cache(maxsize=model_cache_size("keras"))
def _load_bundle(folder, identifier, fingerprint):
    import tensorflow as tf
    from .model_layers import MaskedConvPool, architecture_of

    bundle = bundle_directory(folder, identifier)
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    if (
        metadata["model_id"] != identifier
        or metadata["preprocessing"] != PREPROCESSING_VERSION
    ):
        raise ValueError("Incompatible model identity or preprocessing")
    thresholds = metadata["thresholds"]
    if not 0 <= thresholds["low"] < thresholds["high"] <= 1:
        raise ValueError("Invalid thresholds")
    model_path = bundle / "model.keras"
    if sha256_file(model_path) != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=True,
        custom_objects={"email_security>MaskedConvPool": MaskedConvPool},
    )
    architecture = architecture_of(model)
    if metadata.get("architecture", architecture) != architecture:
        raise ValueError("Model architecture does not match metadata")
    return model, metadata


def predict_scores(model, texts):
    import tensorflow as tf

    values = np.asarray(
        model(tf.constant(list(texts)), training=False).numpy(), dtype=float
    ).ravel()
    if len(values) != len(texts):
        raise ValueError("Classifier returned an unexpected number of scores")
    return values


def analyze_with_keras(mail, bundle_id=None, *, progress=None):
    from .progress import step

    started = perf_counter()
    with step(progress, "keras_load"):
        model, metadata = load_bundle(bundle_id)
    loaded = perf_counter()
    with step(progress, "keras_classify"):
        return classify_loaded(mail, model, metadata, started, loaded)


def classify_loaded(mail, model, metadata, started, loaded):
    from .keras_diagnostics import describe, options
    from .model_layers import architecture_of, text_vectorizer

    text = mail_text(mail)

    diagnostics = None
    if options().get("enabled", True):
        try:
            diagnostics = describe(model, metadata, mail, text)
        except Exception as exc:
            diagnostics = {"status": "unavailable", "error_type": type(exc).__name__}
    prepared = perf_counter()
    try:
        import tensorflow as tf

        count = (diagnostics or {}).get("tokens_used")
        if count is None:
            count = np.count_nonzero(
                text_vectorizer(model)(tf.constant([text])).numpy()
            )
        if not count:
            raise AnalysisError("Brak tokenów do analizy.", code="keras_empty_input")
        score = float(predict_scores(model, [text])[0])
        inferred = perf_counter()
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
    except AnalysisError:
        raise
    except (ValueError, TypeError, RuntimeError, tf.errors.OpError) as exc:
        raise AnalysisError(
            "Model Keras nie ukończył analizy.", code="keras_inference"
        ) from exc
    result = text_classifier_analysis(score, metadata["thresholds"], "Keras")
    details = {
        "model": metadata["model_id"],
        "model_sha256": metadata["model_sha256"],
        "architecture": architecture_of(model),
        "experiment_id": metadata.get("experiment_id"),
        "model_settings": metadata.get("settings"),
        "model_versions": {
            "tensorflow": metadata.get("tensorflow"),
            "keras": metadata.get("keras"),
        },
        "score": score,
        "thresholds": metadata["thresholds"],
        "dataset_id": metadata["dataset_id"],
        "training_languages": metadata.get("training_languages", ["en"]),
        "training_data_origin": metadata.get("training_data_origin", "real"),
        "research_profile": metadata.get("profile", "historical"),
    }
    if diagnostics is not None:
        diagnostics.update(
            score=score,
            thresholds=dict(metadata["thresholds"]),
            verdict=result["verdict"],
            load_seconds=loaded - started,
            preparation_seconds=prepared - loaded,
            inference_seconds=inferred - prepared,
        )
        details["diagnostics"] = diagnostics
    return result, details
