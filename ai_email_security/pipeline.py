from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from . import __version__
from .analyzer import ENGINES, build_report, validate_bundle_selection
from .comparison import (
    INPUT_PROFILES,
    capture_result,
    engine_input,
    resolve_engines,
    run_engine,
)
from .eml_reader import read_eml, read_text
from .ollama_client import MODEL, call_model
from .progress import emit, step
from .qwen_prompts import ROLE_PROMPTS, final_data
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

    def independent_results(
        self,
        *,
        engines=PIPELINE_ENGINES,
        bundles=None,
        input_profile="existing_systems",
    ):
        selected = resolve_engines(engines)
        bundles = {} if bundles is None else bundles
        if not isinstance(bundles, dict) or set(bundles) - set(selected):
            raise ValueError("Invalid pipeline bundle mapping")
        for engine, bundle_id in bundles.items():
            validate_bundle_selection(engine, bundle_id)
        return {
            engine: self.independent(
                engine, bundle_id=bundles.get(engine), input_profile=input_profile
            )
            for engine in selected
        }

    def qwen_role(self, role, data, input_profile):
        system = ROLE_PROMPTS[role]
        stage_name = f"qwen_{role}"

        def run():
            diagnostics = {}
            analysis = call_model(
                data, system=system, role=role, diagnostics=diagnostics
            )
            return build_report(
                self.mail,
                self.signals if input_profile != "layered_subject_body" else [],
                "qwen",
                analysis,
                {
                    "model": diagnostics.get("response_model") or MODEL,
                    "model_confirmed": bool(diagnostics.get("response_model")),
                    "role": role,
                    "diagnostics": diagnostics,
                },
            )

        emit(self.progress, stage_name, "running")
        item = capture_result("qwen", MODEL, input_profile, run)
        item["role"] = role
        emit(self.progress, stage_name, item["status"], item["seconds"])
        return item

    def layered(
        self, *, engines=PIPELINE_ENGINES, bundles=None, include_technical=True
    ):
        selected = resolve_engines(engines)
        if "qwen" not in selected:
            raise ValueError("The layered system requires the preceding Qwen stage")
        chosen = tuple(engine for engine in PIPELINE_ENGINES if engine in selected)
        input_profile = "existing_systems" if include_technical else "subject_body"
        started = perf_counter()
        results = self.independent_results(
            engines=chosen, bundles=bundles, input_profile=input_profile
        )
        excluded = tuple(engine for engine in PIPELINE_ENGINES if engine not in chosen)
        email, _ = engine_input(self.mail, self.signals, ENGINES["qwen"], input_profile)
        data = final_data(
            email, self.technical if include_technical else None, results, excluded
        )
        final = self.qwen_role(
            "final",
            data,
            "layered_full" if include_technical else "layered_subject_body",
        )
        with step(self.progress, "report"):
            return self.layered_report(
                results, final, excluded, include_technical, started
            )

    def layered_report(self, results, final, excluded, include_technical, started):
        missing = [
            engine for engine, item in results.items() if item["status"] != "success"
        ]
        status = (
            "incomplete"
            if final["status"] != "success"
            else "limited"
            if missing
            else "completed"
        )
        return {
            "schema_version": "layered-v1",
            "code_version": __version__,
            "analysis_id": uuid4().hex,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "scope": "full" if include_technical else "subject_body",
            "input_kind": self.mail.get("input_kind"),
            "language": self.mail.get("language"),
            "technical": self.technical if include_technical else None,
            "rule_signals": self.signals if include_technical else [],
            "excluded_stages": list(excluded),
            "missing_stages": missing,
            "results": results,
            "final": final,
            "parsing_seconds": self.parsing_seconds,
            "technical_seconds": self.technical_seconds,
            "total_seconds": self.parsing_seconds
            + self.technical_seconds
            + perf_counter()
            - started,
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


def analyze_pipeline(raw, *, bundles=None, reputation=False, progress=None):
    return prepare_eml(raw, reputation=reputation, progress=progress).layered(
        bundles=bundles
    )


def analyze_pipeline_text(
    subject, body, *, bundles=None, reputation=False, progress=None
):
    return prepare_text(
        subject, body, reputation=reputation, progress=progress
    ).layered(bundles=bundles)
