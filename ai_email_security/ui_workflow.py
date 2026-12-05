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
RESULT_KEYS = (
    "report",
    "analysis_error",
    "prepared_mail",
    "progress_events",
    "progress_status",
    "progress_seconds",
)
DETAIL_WIDGET_PREFIX = "analysis-"


def clear_analysis(state):
    for key in RESULT_KEYS:
        state.pop(key, None)


def clear_detail_selection(state, scope=None):
    prefix = (
        DETAIL_WIDGET_PREFIX if scope is None else f"{DETAIL_WIDGET_PREFIX}{scope}-"
    )
    for key in list(state):
        if key.startswith(prefix) and (key.endswith("-case") or "-detail-" in key):
            state.pop(key, None)


def suspend_analysis(state):
    scope = state.pop("active_analysis_scope", None)
    request_key = state.pop("request_key", None)
    if scope is not None:
        cache = state.setdefault("analysis_cache", {})
        saved = {key: state[key] for key in RESULT_KEYS if key in state}
        if saved:
            cache[scope] = (request_key, saved)
        else:
            cache.pop(scope, None)
    clear_analysis(state)


def activate_analysis(state, scope, request_key, message_key):
    if state.get("message_key") != message_key:
        clear_analysis(state)
        clear_detail_selection(state)
        for key in (
            "analysis_cache",
            "qwen_language_checks",
            "request_key",
            "active_analysis_scope",
        ):
            state.pop(key, None)
        state["message_key"] = message_key
    elif state.get("active_analysis_scope") != scope:
        suspend_analysis(state)
    if state.get("active_analysis_scope") == scope:
        if state.get("request_key") != request_key:
            clear_analysis(state)
            clear_detail_selection(state, scope)
    else:
        saved = state.setdefault("analysis_cache", {}).pop(scope, None)
        if saved and saved[0] == request_key:
            state.update(saved[1])
        else:
            clear_detail_selection(state, scope)
    state["active_analysis_scope"] = scope
    state["request_key"] = request_key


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


def bundle_metadata(engine, bundle_id):
    if engine not in BUNDLE_FILES or not bundle_id:
        return {}
    root = project_path("models")
    if engine == "xgboost":
        root /= "xgboost"
    try:
        directory = bundle_directory(root, bundle_id)
        path = directory / "metadata.json"
        if path.resolve().parent != directory or path.stat().st_size > METADATA_BYTES:
            return {}
        metadata = read_json(path)
        if metadata.get("model_id") == bundle_id:
            return {
                "model": bundle_id,
                "profile": metadata.get("profile")
                or ("historical" if engine == "keras" else None),
                "purpose": metadata.get("purpose"),
                "training_data_origin": metadata.get("training_data_origin"),
            }
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {}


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


def analysis_outcomes(report, engine, error=None):
    if report is None:
        if (
            error
            and engine in ("qwen", *BUNDLE_FILES)
            and error.get("status") in ("error", "unavailable")
        ):
            yield engine, None, error["status"]
        return
    if report.get("schema_version") == "batch-v1":
        for case in report["results"]:
            error = case.get("error")
            if error is not None:
                error = {**error, "status": case["status"]}
            yield from analysis_outcomes(case.get("report"), engine, error)
        return
    if isinstance(report.get("results"), dict):
        for item in report["results"].values():
            yield item["engine"], item.get("model"), item["status"]
        if final := report.get("final"):
            yield final["engine"], final.get("model"), final["status"]
    else:
        yield engine, report.get("model"), "success"


def update_engine_checks(checks, identities, report, engine, error=None):
    observed = {}
    for name, actual, status in analysis_outcomes(report, engine, error):
        if actual and identities.get(name) != actual:
            continue
        observed.setdefault(name, set()).add(status)
    for name, statuses in observed.items():
        if "success" in statuses:
            state = "available"
            description = (
                "Odpowiedział w ostatniej analizie"
                if len(statuses) == 1
                else "Odpowiedział; wystąpiły też błędy"
            )
        elif "unavailable" in statuses:
            state, description = "unavailable", "Niedostępny w ostatniej analizie"
        else:
            state, description = "unchecked", "Błąd podczas ostatniej analizy"
        checks[name] = (identities.get(name), state, description)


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
