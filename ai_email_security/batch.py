from collections import Counter
from collections.abc import Sequence
from time import perf_counter

from . import __version__
from .analyzer import analyze
from .config import SETTINGS
from .eml_reader import InputError, MAX_BYTES
from .ollama_client import EngineUnavailable, error_details


def analyze_batch(files, *, analyze_one=analyze):
    limits = SETTINGS["limits"]
    if (
        not isinstance(files, Sequence)
        or isinstance(files, (str, bytes, bytearray))
        or not 1 <= len(files) <= limits["batch_files"]
    ):
        raise InputError(f"Wybierz od 1 do {limits['batch_files']} plików EML.")
    if sum(len(raw) for raw in files if isinstance(raw, bytes)) > limits["batch_bytes"]:
        raise InputError("Łączny rozmiar wiadomości przekracza limit jednego żądania.")
    started = perf_counter()
    results = [analyze_case(index, raw, analyze_one) for index, raw in enumerate(files)]
    return {
        "schema_version": "batch-v1",
        "code_version": __version__,
        "count": len(results),
        "statuses": dict(Counter(item["status"] for item in results)),
        "total_seconds": perf_counter() - started,
        "results": results,
    }


def analyze_case(index, raw, analyze_one):
    started = perf_counter()
    result = {"index": index, "status": "completed", "report": None, "error": None}
    try:
        if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
            raise InputError("Plik jest pusty, nieprawidłowy lub za duży.")
        report = analyze_one(raw)
        result["report"] = report
        if report.get("status") in ("limited", "incomplete"):
            result["status"] = report["status"]
    except InputError:
        result.update(
            status="rejected",
            error={
                "code": "input_error",
                "message": "Nie można odczytać wiadomości w ustalonych limitach.",
            },
        )
    except Exception as exc:
        result.update(
            status="unavailable" if isinstance(exc, EngineUnavailable) else "error",
            error=error_details(exc),
        )
    result["seconds"] = perf_counter() - started
    return result
