from datetime import datetime, timezone
from time import perf_counter
from . import __version__
from .eml_reader import read_eml, read_text
from .rules import find_signals
from .ollama_client import analyze_with_model, MODEL


def analyze(raw, engine="qwen"):
    if engine not in ENGINES:
        raise ValueError("Unknown analysis engine")
    return analyze_message(read_eml(raw), engine)


def analyze_text(subject, body, engine="qwen"):
    if engine not in ENGINES:
        raise ValueError("Unknown analysis engine")
    return analyze_message(read_text(subject, body), engine)


def analyze_message(mail, engine="qwen"):
    if engine not in ENGINES:
        raise ValueError("Unknown analysis engine")
    return analyze_prepared(mail, find_signals(mail), engine)


def analyze_prepared(mail, signals, engine, *, language=None):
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
                report = _analyze(mail, signals, engine, language)
            except Exception as exc:
                error_record(record, exc, started)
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
    return _analyze(mail, signals, engine, language)


def qwen_adapter(mail, signals):
    diagnostics = {}
    result = analyze_with_model(mail, signals, diagnostics=diagnostics)
    return result, {
        "model": diagnostics.get("response_model") or MODEL,
        "diagnostics": diagnostics,
    }


def keras_adapter(mail, signals):
    from .keras_client import analyze_with_keras

    return analyze_with_keras(mail)


ENGINES = {
    "keras": {"run": keras_adapter, "input": "subject_body", "model": None},
    "qwen": {"run": qwen_adapter, "input": "email_metadata_rules", "model": MODEL},
}


def _analyze(mail, signals, engine, language):
    result, details = ENGINES[engine]["run"](mail, signals)
    limitations = "Ocena modelu, nie prawdopodobieństwo. Brak wykrytych sygnałów nie gwarantuje bezpieczeństwa. Nie skanowano zawartości załączników ani stron docelowych."
    if mail.get("input_kind") == "pasted":
        limitations += (
            " Przy wklejonej treści nagłówki i metadane załączników są niedostępne."
        )
    if details.get("training_data_origin") == "synthetic":
        limitations += " Model wytrenowano na danych syntetycznych; wynik nie potwierdza jakości na rzeczywistej poczcie."
    if language is not None:
        details["language"] = language
        if engine == "keras":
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
