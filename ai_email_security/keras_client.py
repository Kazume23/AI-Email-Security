import hashlib
import json
import math
import numpy as np
from time import perf_counter
from functools import lru_cache
from pathlib import Path
from .config import SETTINGS, project_path
from .evaluation import classify_score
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
        if (
            not isinstance(identifier, str)
            or not identifier
            or Path(identifier).name != identifier
        ):
            raise ValueError("Invalid model bundle path")
        bundle = (folder / identifier).resolve()
        if bundle.parent != folder:
            raise ValueError("Invalid model bundle path")
        paths = (bundle / "metadata.json", bundle / "model.keras")
        if any(path.resolve().parent != bundle for path in paths):
            raise ValueError("Model files must belong to their bundle")
        stats = [path.stat() for path in paths]
        fingerprint = tuple(
            (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) for stat in stats
        )
        if expected_hash is not None:
            with paths[1].open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                    raise ValueError("Frozen model checksum mismatch")
        return _load_bundle(folder, identifier, fingerprint)
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise EngineUnavailable(
            "Nie można wczytać modelu Keras. Sprawdź pliki modelu i uruchom aplikację przez run_demo.py (UTF-8). Ponowny trening nie musi być potrzebny.",
            code="keras_model_unavailable",
        ) from exc


@lru_cache(maxsize=1)
def _load_bundle(folder, identifier, fingerprint):
    import tensorflow as tf
    from .model_layers import MaskedConvPool, architecture_of

    bundle = (folder / identifier).resolve()
    if bundle.parent != folder:
        raise ValueError("Invalid model bundle path")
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
    with model_path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != metadata["model_sha256"]
        ):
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


def analyze_with_keras(mail):
    started = perf_counter()
    model, metadata = load_bundle()
    loaded = perf_counter()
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
    verdict, risk = classify_score(score, metadata["thresholds"])
    recommendations = {
        "safe": "Zachowaj ostrożność przy udostępnianiu danych i otwieraniu załączników.",
        "suspicious": "Zweryfikuj prośbę przez znany, niezależny kanał kontaktu.",
        "dangerous": "Wstrzymaj działanie i zweryfikuj wiadomość z nadawcą przez niezależny kanał.",
    }
    result = {
        "verdict": verdict,
        "risk": risk,
        "evidence": [],
        "explanation": "Klasyfikacja na podstawie tematu i treści. Model Keras nie wyznacza przyczyn dla pojedynczych fragmentów tekstu.",
        "recommendation": recommendations[verdict],
    }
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
    }
    if diagnostics is not None:
        diagnostics.update(
            score=score,
            thresholds=dict(metadata["thresholds"]),
            verdict=verdict,
            load_seconds=loaded - started,
            preparation_seconds=prepared - loaded,
            inference_seconds=inferred - prepared,
        )
        details["diagnostics"] = diagnostics
    return result, details
