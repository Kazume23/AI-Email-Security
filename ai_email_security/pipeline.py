from time import perf_counter

from .analyzer import ENGINES, validate_bundle_selection
from .comparison import INPUT_PROFILES, resolve_engines, run_engine
from .eml_reader import read_eml, read_text
from .progress import step
from .rules import inspect_technical
from .signals import signal_descriptions


PIPELINE_ENGINES = tuple(ENGINES)


class AnalysisSession:
    def __init__(self, mail, technical, parsing_seconds, technical_seconds, progress):
        self.mail = mail
        self.technical = technical
        self.signals = signal_descriptions(technical)
        self.parsing_seconds = parsing_seconds
        self.technical_seconds = technical_seconds
        self.progress = progress
        self._independent = {}

    def independent(self, engine, *, input_profile="existing_systems", bundle_id=None):
        if engine not in ENGINES or input_profile not in INPUT_PROFILES:
            raise ValueError("Invalid analysis configuration")
        validate_bundle_selection(engine, bundle_id)
        key = (engine, input_profile, bundle_id)
        if key not in self._independent:
            self._independent[key] = run_engine(
                self.mail,
                self.signals,
                engine,
                input_profile,
                bundle_id,
                self.technical,
                progress=self.progress,
            )
        return self._independent[key]

    def independent_results(self, *, engines=PIPELINE_ENGINES, bundles=None):
        selected = resolve_engines(engines)
        bundles = {} if bundles is None else bundles
        if not isinstance(bundles, dict) or set(bundles) - set(selected):
            raise ValueError("Invalid pipeline bundle mapping")
        for engine, bundle_id in bundles.items():
            validate_bundle_selection(engine, bundle_id)
        return {
            engine: self.independent(engine, bundle_id=bundles.get(engine))
            for engine in selected
        }


def prepare_input(read, *, reputation=False, progress=None):
    started = perf_counter()
    with step(progress, "read_email"):
        mail = read()
    parsed = perf_counter()
    technical = inspect_technical(mail, reputation=reputation, progress=progress)
    return AnalysisSession(
        mail, technical, parsed - started, perf_counter() - parsed, progress
    )


def prepare_eml(raw, *, reputation=False, progress=None):
    return prepare_input(
        lambda: read_eml(raw, progress=progress),
        reputation=reputation,
        progress=progress,
    )


def prepare_text(subject, body, *, reputation=False, progress=None):
    return prepare_input(
        lambda: read_text(subject, body, progress=progress),
        reputation=reputation,
        progress=progress,
    )
