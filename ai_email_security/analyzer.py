from datetime import datetime, timezone
from time import perf_counter
from . import __version__
from .eml_reader import read_eml, read_text
from .rules import inspect_technical
from .signals import signal_descriptions
from .ollama_client import AnalysisError, analyze_with_model, MODEL
from .progress import step


def analyze(raw, engine="qwen", *, bundle_id=None, reputation=False, progress=None):
    return analyze_input(
        lambda: read_eml(raw, progress=progress),
        engine,
        bundle_id,
        reputation,
        progress,
    )


def analyze_text(
    subject, body, engine="qwen", *, bundle_id=None, reputation=False, progress=None
):
    return analyze_input(
        lambda: read_text(subject, body, progress=progress),
        engine,
        bundle_id,
        reputation,
        progress,
    )


def analyze_message(mail, engine="qwen", *, bundle_id=None, reputation=False):
    return analyze_input(lambda: mail, engine, bundle_id, reputation)


def analyze_input(read, engine, bundle_id, reputation=False, progress=None):
    if engine not in ENGINES:
        raise ValueError("Unknown analysis engine")
    validate_bundle_selection(engine, bundle_id)
    with step(progress, "read_email"):
        mail = read()
    technical = inspect_technical(mail, reputation=reputation, progress=progress)
    with step(progress, engine):
        report = analyze_prepared(
            mail,
            signal_descriptions(technical),
            engine,
            bundle_id=bundle_id,
            technical=technical,
            progress=progress,
        )
    with step(progress, "report"):
        report["technical"] = technical
    return report


def analyze_prepared(
    mail,
    signals,
    engine,
    *,
    language=None,
    bundle_id=None,
    technical=None,
    progress=None,
):
    language = mail.get("language") if language is None else language
    if engine == "keras":
        from .keras_diagnostics import (
            new_record,
            options,
            write_log,
            error_record,
            rule_summary,
        )

        if options().get("enabled", True):
            started = perf_counter()
            record = new_record()
            try:
                report = _analyze(
                    mail, signals, engine, language, bundle_id, technical, progress
                )
            except Exception as exc:
                error_record(record, exc, started)
                if isinstance(exc, AnalysisError):
                    exc.diagnostics = {**exc.diagnostics, **record}
                raise
            diagnostics = report.get("diagnostics", {})
            diagnostics.update(record)
            diagnostics.update(
                total_seconds=perf_counter() - started,
                rule_summary=rule_summary(report["rule_signals"]),
            )
            diagnostics.setdefault("status", "ok")
            report["diagnostics"] = diagnostics
            write_log(diagnostics)
            return report
    return _analyze(mail, signals, engine, language, bundle_id, technical, progress)


def qwen_adapter(mail, signals, *, technical=None):
    diagnostics = {}
    result = analyze_with_model(
        mail, signals, diagnostics=diagnostics, technical=technical
    )
    return result, {
        "model": diagnostics.get("response_model") or MODEL,
        "model_confirmed": bool(diagnostics.get("response_model")),
        "diagnostics": diagnostics,
    }


def keras_adapter(mail, signals, bundle_id=None, *, progress=None):
    from .keras_client import analyze_with_keras

    arguments = () if bundle_id is None else (bundle_id,)
    options = {} if progress is None else {"progress": progress}
    return analyze_with_keras(mail, *arguments, **options)


def xgboost_adapter(mail, signals, bundle_id=None, *, progress=None):
    from .xgboost_client import analyze_with_xgboost

    arguments = () if bundle_id is None else (bundle_id,)
    options = {} if progress is None else {"progress": progress}
    return analyze_with_xgboost(mail, *arguments, **options)


ENGINES = {
    "keras": {
        "run": keras_adapter,
        "input": "subject_body",
        "model": None,
        "selectable_bundle": True,
    },
    "xgboost": {
        "run": xgboost_adapter,
        "input": "subject_body",
        "model": None,
        "selectable_bundle": True,
    },
    "qwen": {"run": qwen_adapter, "input": "email_metadata_rules", "model": MODEL},
}


def validate_bundle_selection(engine, bundle_id):
    if bundle_id is not None and (
        not ENGINES[engine].get("selectable_bundle")
        or not isinstance(bundle_id, str)
        or not bundle_id
    ):
        raise ValueError("Invalid engine bundle selection")


def _analyze(mail, signals, engine, language, bundle_id, technical, progress):
    adapter = ENGINES[engine]
    validate_bundle_selection(engine, bundle_id)
    options = (
        {"progress": progress}
        if progress is not None and adapter.get("selectable_bundle")
        else {}
    )
    if bundle_id is not None:
        result, details = adapter["run"](mail, signals, bundle_id, **options)
    elif adapter["input"] == "email_metadata_rules" and technical is not None:
        result, details = adapter["run"](mail, signals, technical=technical)
    else:
        result, details = adapter["run"](mail, signals, **options)
    return build_report(mail, signals, engine, result, details, language=language)


def build_report(mail, signals, engine, result, details, *, language=None):
    adapter = ENGINES[engine]
    details = dict(details)
    language = mail.get("language") if language is None else language
    limitations = "Ocena modelu, nie prawdopodobieństwo. Brak wykrytych sygnałów nie gwarantuje bezpieczeństwa. Załączniki analizowano tylko statycznie w ustalonym zakresie; nie uruchamiano plików, nie skanowano malware ani nie odwiedzano stron."
    if mail.get("input_kind") == "pasted":
        limitations += (
            " Przy wklejonej treści nagłówki i metadane załączników są niedostępne."
        )
    if details.get("training_data_origin") == "synthetic":
        limitations += " Model wytrenowano na danych syntetycznych; wynik nie potwierdza jakości na rzeczywistej poczcie."
    if engine == "keras" and details.get("research_profile") == "historical":
        limitations += " Historyczny model Keras wykazywał nadmiar alarmów w próbach rozwojowych; nie potwierdzono poprawy na nowych danych."
    if language is not None:
        details["language"] = language
        if adapter.get("selectable_bundle"):
            supported = details.get("training_languages", ["en"])
            details["language_scope"] = (
                "training_scope" if language["code"] in supported else "limited"
            )
            if details["language_scope"] == "limited":
                limitations += " Język wiadomości wykracza poza potwierdzony zakres danych treningowych modelu lub pozostaje niepewny. Wynik ma charakter ograniczony."
    return {
        "version": __version__,
        "engine": engine,
        **details,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "analysis": result,
        "rule_signals": signals,
        "limitations": limitations,
    }
