from collections import Counter
from collections.abc import Sequence
from functools import partial
from time import perf_counter

from . import __version__
from .analyzer import analyze
from .config import SETTINGS
from .eml_reader import InputError, MAX_BYTES
from .ollama_client import EngineUnavailable, error_details
from .progress import emit, step
from .reporting import report_status


def analyze_batch(files, *, analyze_one=analyze):
    return process_batch(files, run_case=lambda index, raw: analyze_one(raw))


def validate_batch(files):
    limits = SETTINGS["limits"]
    if (
        not isinstance(files, Sequence)
        or isinstance(files, (str, bytes, bytearray))
        or not 1 <= len(files) <= limits["batch_files"]
    ):
        raise InputError(f"Wybierz od 1 do {limits['batch_files']} plików EML.")
    if sum(len(raw) for raw in files if isinstance(raw, bytes)) > limits["batch_bytes"]:
        raise InputError("Łączny rozmiar wiadomości przekracza limit jednego żądania.")


def process_batch(files, *, run_case, progress=None):
    started = perf_counter()
    with step(progress, "batch_validation"):
        validate_batch(files)
    results = []
    for index, raw in enumerate(files):
        emit(progress, "batch_case", "running", case=index)
        item = analyze_case(index, raw, partial(run_case, index))
        results.append(item)
        outcome = {
            "completed": "success",
            "rejected": "error",
            "incomplete": "error",
        }.get(item["status"], item["status"])
        emit(progress, "batch_case", outcome, item["seconds"], case=index)
    with step(progress, "report"):
        statuses = dict(Counter(item["status"] for item in results))
        status = (
            "completed"
            if statuses.get("completed") == len(results)
            else "limited"
            if statuses.get("completed") or statuses.get("limited")
            else "incomplete"
        )
        return {
            "schema_version": "batch-v1",
            "code_version": __version__,
            "count": len(results),
            "status": status,
            "statuses": statuses,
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
        result["status"] = report_status(report)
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
