from contextlib import contextmanager
from time import perf_counter

from .ollama_client import EngineUnavailable


def emit(progress, stage, status, seconds=None):
    if progress is not None:
        progress({"stage": stage, "status": status, "seconds": seconds})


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
