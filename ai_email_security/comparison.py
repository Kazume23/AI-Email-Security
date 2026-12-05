from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from . import __version__
from .analyzer import ENGINES, analyze_prepared, validate_bundle_selection
from .eml_reader import read_eml, read_text
from .ollama_client import EngineUnavailable, error_details
from .progress import emit, step
from .rules import inspect_technical
from .signals import signal_descriptions


INPUT_PROFILES = ("existing_systems", "subject_body")
DEFAULT_ENGINES = ("keras", "qwen")


def engine_input(mail, signals, adapter, profile):
    if profile == "subject_body":
        if adapter["input"] not in ("email_metadata_rules", "subject_body"):
            raise ValueError("Adapter does not support the controlled text profile")
        return {
            "headers": {"Subject": mail["headers"]["Subject"]},
            "text": mail["text"],
        }, []
    return mail, signals


def capture_result(engine, model, input_profile, run):
    timer = perf_counter()
    item = dict(
        engine=engine,
        model=model,
        input_profile=input_profile,
        status="error",
        verdict=None,
        risk=None,
        score=None,
        thresholds=None,
        evidence=None,
        categories=None,
        analysis_limitations=None,
        explanation=None,
        recommendation=None,
        limitations=None,
        truncation=None,
        error=None,
        report=None,
    )
    try:
        report = run()
        diagnostics = report.get("diagnostics", {})
        analysis = report["analysis"]
        item.update(
            status="success",
            model=report["model"],
            report=report,
            verdict=analysis["verdict"],
            risk=analysis["risk"],
            evidence=analysis.get("evidence"),
            categories=analysis.get("categories"),
            analysis_limitations=analysis.get("limitations"),
            explanation=analysis.get("explanation"),
            recommendation=analysis.get("recommendation"),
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
    return item


def run_engine(
    mail,
    signals,
    engine,
    input_profile="existing_systems",
    bundle_id=None,
    technical=None,
    progress=None,
):
    adapter = ENGINES[engine]

    def run():
        model_mail, model_signals = engine_input(mail, signals, adapter, input_profile)
        return analyze_prepared(
            model_mail,
            model_signals,
            engine,
            language=mail.get("language"),
            bundle_id=bundle_id,
            technical=None if input_profile == "subject_body" else technical,
            progress=progress,
        )

    profile = "subject_body" if input_profile == "subject_body" else adapter["input"]
    emit(progress, engine, "running")
    result = capture_result(engine, bundle_id or adapter["model"], profile, run)
    emit(progress, engine, result["status"], result["seconds"])
    return result


def resolve_engines(engines=None):
    selected = tuple(DEFAULT_ENGINES if engines is None else engines)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - ENGINES.keys()
    ):
        raise ValueError("Invalid comparison engines")
    return selected


def compare_prepared(
    mail,
    signals,
    *,
    input_profile="existing_systems",
    engines=None,
    bundles=None,
    technical=None,
    parsing_seconds=0.0,
    progress=None,
):
    if input_profile not in INPUT_PROFILES:
        raise ValueError("Unknown comparison input profile")
    selected = resolve_engines(engines)
    bundles = {} if bundles is None else bundles
    if not isinstance(bundles, dict) or set(bundles) - set(selected):
        raise ValueError("Invalid comparison bundle mapping")
    for engine, bundle_id in bundles.items():
        validate_bundle_selection(engine, bundle_id)
    started = perf_counter()
    results = {
        engine: run_engine(
            mail,
            signals,
            engine,
            input_profile,
            bundles.get(engine),
            technical,
            progress=progress,
        )
        for engine in selected
    }
    with step(progress, "report"):
        successful = [item for item in results.values() if item["status"] == "success"]
        return {
            "schema_version": "comparison-v1",
            "code_version": __version__,
            "comparison_id": uuid4().hex,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "parsing_seconds": parsing_seconds,
            "total_seconds": parsing_seconds + perf_counter() - started,
            "results": results,
            "language": mail.get("language"),
            "rule_signals": signals,
            "technical": technical,
            "agreement": len({item["verdict"] for item in successful}) == 1
            if len(successful) == len(results) and len(results) > 1
            else None,
            "comparison_scope": "shared_subject_body"
            if input_profile == "subject_body"
            else "existing_systems_different_inputs",
        }


def compare(
    raw,
    *,
    input_profile="existing_systems",
    engines=None,
    bundles=None,
    reputation=False,
    progress=None,
):
    return compare_input(
        lambda: read_eml(raw, progress=progress),
        input_profile,
        engines,
        bundles,
        reputation,
        progress,
    )


def compare_text(
    subject,
    body,
    *,
    input_profile="existing_systems",
    engines=None,
    bundles=None,
    reputation=False,
    progress=None,
):
    return compare_input(
        lambda: read_text(subject, body, progress=progress),
        input_profile,
        engines,
        bundles,
        reputation,
        progress,
    )


def compare_input(
    read, input_profile, engines, bundles, reputation=False, progress=None
):
    if input_profile not in INPUT_PROFILES:
        raise ValueError("Unknown comparison input profile")
    started = perf_counter()
    with step(progress, "read_email"):
        mail = read()
    technical = inspect_technical(mail, reputation=reputation, progress=progress)
    signals = signal_descriptions(technical)
    return compare_prepared(
        mail,
        signals,
        input_profile=input_profile,
        engines=engines,
        bundles=bundles,
        technical=technical,
        parsing_seconds=perf_counter() - started,
        progress=progress,
    )
