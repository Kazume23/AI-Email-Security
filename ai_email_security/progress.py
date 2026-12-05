from contextlib import contextmanager
from time import perf_counter

from .ollama_client import EngineUnavailable


def emit(progress, stage, status, seconds=None, *, case=None):
    if progress is not None:
        event = {"stage": stage, "status": status, "seconds": seconds}
        if case is not None:
            event["case"] = case
        progress(event)


@contextmanager
def step(progress, stage):
    started = perf_counter()
    emit(progress, stage, "running")
    outcome = {"status": "success"}
    try:
        yield outcome
    except Exception as exc:
        emit(
            progress,
            stage,
            "unavailable" if isinstance(exc, EngineUnavailable) else "error",
            perf_counter() - started,
        )
        raise
    else:
        emit(progress, stage, outcome["status"], perf_counter() - started)
