import re

from .artifacts import artifact_fingerprint, bundle_directory, read_json
from .batch import process_batch
from .comparison import compare_prepared
from .config import project_path
from .ollama_client import AnalysisError, EngineUnavailable
from .pipeline import prepare_eml, prepare_text
from .progress import step
from .text_features import PREPROCESSING_VERSION


BUNDLE_FILES = {
    "keras": ("metadata.json", "model.keras"),
    "xgboost": ("metadata.json", "model.ubj", "vectorizer.json"),
}
METADATA_BYTES = 2 * 1024 * 1024
CONFIGURED = "@configured"


def requested_bundle(engine):
    try:
        if engine == "keras":
            from .keras_client import selected_bundle
        elif engine == "xgboost":
            from .xgboost_client import selected_bundle
        else:
            raise ValueError("Invalid bundle engine")
        selected = selected_bundle()
        return selected if isinstance(selected, str) and selected else None
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return None


def configured_bundles():
    return {engine: requested_bundle(engine) for engine in BUNDLE_FILES}


def probe_engine(engine, bundle_id=None):
    if engine == "qwen":
        from .ollama_client import ollama_snapshot

        try:
            snapshot = ollama_snapshot()
        except Exception:
            return "unchecked", "Nie udało się sprawdzić Ollamy"
        if snapshot.get("model_present") is True:
            return "available", "Ollama odpowiada, model jest zainstalowany"
        if snapshot.get("model_present") is False:
            return "unavailable", "Brak modelu w Ollamie"
        return "unavailable", "Brak potwierdzenia połączenia z Ollamą"
    if engine not in BUNDLE_FILES:
        raise ValueError("Invalid bundle engine")
    if not bundle_id:
        return "unavailable", "Brak wskazania artefaktu"
    try:
        if engine == "keras":
            from .keras_client import load_bundle
        else:
            from .xgboost_client import load_bundle
        load_bundle(bundle_id)
    except (AnalysisError, ImportError, OSError, ValueError, RuntimeError):
        return "unavailable", "Nie można wczytać artefaktu"
    return "available", "Artefakt wczytany i zweryfikowany"


def available_bundles(engine):
    root = project_path("models")
    if engine == "xgboost":
        root /= "xgboost"
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name, reverse=True)
    except OSError:
        return []
    choices = []
    for entry in entries:
        if not entry.is_dir() or not re.fullmatch(r"[A-Za-z0-9._-]{1,160}", entry.name):
            continue
        try:
            directory = bundle_directory(root, entry.name)
            artifact_fingerprint(directory, BUNDLE_FILES[engine])
            metadata_file = directory / "metadata.json"
            if metadata_file.stat().st_size > METADATA_BYTES:
                continue
            metadata = read_json(metadata_file)
            thresholds = metadata["thresholds"]
            if (
                metadata["model_id"] == entry.name
                and metadata.get("preprocessing") == PREPROCESSING_VERSION
                and re.fullmatch(r"[0-9a-f]{64}", metadata["model_sha256"])
                and 0 <= thresholds["low"] < thresholds["high"] <= 1
            ):
                choices.append(entry.name)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return choices


def run_one(
    kind, content, engine, *, bundles, compare_engines, reputation, progress=None
):
    if kind == "eml":
        session = prepare_eml(content, reputation=reputation, progress=progress)
    elif kind == "pasted":
        session = prepare_text(*content, reputation=reputation, progress=progress)
    else:
        raise ValueError("Invalid input kind")
    if engine == "layered":
        report = session.layered(bundles=bundles)
    elif engine == "agents":
        report = session.multiagent()
    elif engine == "compare":
        report = compare_prepared(
            session.mail,
            session.signals,
            engines=compare_engines,
            bundles=bundles,
            technical=session.technical,
            parsing_seconds=session.parsing_seconds + session.technical_seconds,
            progress=progress,
        )
    else:
        item = session.independent(engine, bundle_id=bundles.get(engine))
        if item["status"] != "success":
            return None, {**item["error"], "status": item["status"]}, session.mail
        with step(progress, "report"):
            report = {
                **item["report"],
                "technical": session.technical,
                "analysis_seconds": item["seconds"],
            }
    return report, None, session.mail


def run_batch(files, engine, *, bundles, compare_engines, reputation, progress=None):
    prepared = {}

    def run_case(index, raw):
        def case_progress(event):
            if progress is not None:
                progress({**event, "case": index})

        report, error, mail = run_one(
            "eml",
            raw,
            engine,
            bundles=bundles,
            compare_engines=compare_engines,
            reputation=reputation,
            progress=case_progress if progress else None,
        )
        if error is not None:
            error_type = (
                EngineUnavailable if error["status"] == "unavailable" else AnalysisError
            )
            raise error_type(
                error["message"],
                code=error["code"],
                diagnostics=error.get("diagnostics"),
            )
        prepared[index] = mail
        return report

    return process_batch(files, run_case=run_case, progress=progress), None, prepared
