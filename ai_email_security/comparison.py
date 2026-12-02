from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from . import __version__
from .analyzer import ENGINES, analyze_prepared
from .eml_reader import read_eml
from .ollama_client import EngineUnavailable, error_details
from .rules import find_signals


INPUT_PROFILES = ("existing_systems", "subject_body")


def engine_input(mail, signals, adapter, profile):
    if profile == "subject_body":
        if adapter["input"] not in ("email_metadata_rules", "subject_body"):
            raise ValueError("Adapter does not support the controlled text profile")
        return {
            "headers": {"Subject": mail["headers"]["Subject"]},
            "text": mail["text"],
        }, []
    return mail, signals


def compare(raw, *, input_profile="existing_systems"):
    if input_profile not in INPUT_PROFILES:
        raise ValueError("Unknown comparison input profile")
    started = perf_counter()
    mail = read_eml(raw)
    signals = find_signals(mail)
    parsing_seconds = perf_counter() - started
    results = {}
    for engine, adapter in ENGINES.items():
        timer = perf_counter()
        item = dict(
            engine=engine,
            model=adapter["model"],
            input_profile="subject_body"
            if input_profile == "subject_body"
            else adapter["input"],
            status="error",
            verdict=None,
            risk=None,
            score=None,
            thresholds=None,
            evidence=None,
            explanation=None,
            recommendation=None,
            limitations=None,
            truncation=None,
            error=None,
            report=None,
        )
        try:
            model_mail, model_signals = engine_input(
                mail, signals, adapter, input_profile
            )
            report = analyze_prepared(model_mail, model_signals, engine)
            diagnostics = report.get("diagnostics", {})
            item.update(
                status="success",
                model=report["model"],
                report=report,
                verdict=report["analysis"]["verdict"],
                risk=report["analysis"]["risk"],
                evidence=report["analysis"].get("evidence"),
                explanation=report["analysis"].get("explanation"),
                recommendation=report["analysis"].get("recommendation"),
                score=report.get("score"),
                thresholds=report.get("thresholds"),
                limitations=report["limitations"],
                truncation={
                    key: diagnostics.get(key)
                    for key in (
                        "tokens_before_limit",
                        "tokens_used",
                        "tokens_omitted",
                        "full_text_processed",
                    )
                }
                if "tokens_used" in diagnostics
                else None,
            )
        except Exception as exc:
            item["status"] = (
                "unavailable" if isinstance(exc, EngineUnavailable) else "error"
            )
            item["error"] = error_details(exc)
        item["seconds"] = perf_counter() - timer
        results[engine] = item
    successful = [item for item in results.values() if item["status"] == "success"]
    return {
        "schema_version": "comparison-v1",
        "code_version": __version__,
        "comparison_id": uuid4().hex,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "parsing_seconds": parsing_seconds,
        "total_seconds": perf_counter() - started,
        "results": results,
        "rule_signals": signals,
        "agreement": len({item["verdict"] for item in successful}) == 1
        if len(successful) == len(results) and len(results) > 1
        else None,
        "comparison_scope": "shared_subject_body"
        if input_profile == "subject_body"
        else "existing_systems_different_inputs",
    }
