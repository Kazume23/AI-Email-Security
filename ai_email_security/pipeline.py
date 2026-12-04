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
from .qwen_prompts import ROLE_PROMPTS, final_data, social_data, technical_data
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
        inference_profile = (
            "subject_body"
            if ENGINES[engine]["input"] == "subject_body"
            else input_profile
        )
        key = (engine, inference_profile, bundle_id)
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

    def qwen_role(self, role, make_data, input_profile):
        system = ROLE_PROMPTS[role]
        stage_name = f"qwen_{role}"

        def run():
            diagnostics = {}
            analysis = call_model(
                make_data(), system=system, role=role, diagnostics=diagnostics
            )
            return build_report(
                self.mail,
                self.signals
                if input_profile not in ("layered_subject_body", "agent_social")
                else [],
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

        def make_data():
            email, _ = engine_input(
                self.mail, self.signals, ENGINES["qwen"], input_profile
            )
            return final_data(
                email, self.technical if include_technical else None, results, excluded
            )

        final = self.qwen_role(
            "final",
            make_data,
            "layered_full" if include_technical else "layered_subject_body",
        )
        with step(self.progress, "report"):
            return self.decision_report(
                "layered-v1", results, final, excluded, include_technical, started
            )

    def multiagent(self):
        started = perf_counter()
        results = {
            "social": self.qwen_role(
                "social", lambda: social_data(self.mail), "agent_social"
            ),
            "technical": self.qwen_role(
                "technical",
                lambda: technical_data(self.mail, self.technical),
                "agent_technical",
            ),
        }
        final = self.qwen_role(
            "verifier",
            lambda: final_data(self.mail, self.technical, results, ()),
            "agent_verifier",
        )
        with step(self.progress, "report"):
            return self.decision_report(
                "multiagent-v1", results, final, (), True, started
            )

    def decision_report(
        self, schema, results, final, excluded, include_technical, started
    ):
        issues = [
            {
                "stage": engine,
                "status": item["status"],
                "error_code": (item.get("error") or {}).get("code"),
            }
            for engine, item in results.items()
            if item["status"] != "success"
        ]
        if include_technical:
            reputation = self.technical["reputation"]
            if reputation["status"] in ("partial", "unavailable"):
                issues.append(
                    {
                        "stage": "reputation",
                        "status": reputation["status"],
                        "error_code": reputation.get("error_code"),
                    }
                )
        missing = [issue["stage"] for issue in issues]
        status = (
            "incomplete"
            if final["status"] != "success"
            else "limited"
            if missing
            else "completed"
        )
        if final["status"] != "success":
            issues.append(
                {
                    "stage": final["role"],
                    "status": final["status"],
                    "error_code": (final.get("error") or {}).get("code"),
                }
            )
        limitations = []
        if missing:
            limitations.append(
                "Część etapów nie dostarczyła pełnego wyniku: "
                + ", ".join(missing)
                + ". Brak wyniku nie oznacza braku zagrożeń."
            )
        if final["status"] != "success":
            limitations.append(
                "Końcowa decyzja nie została ukończona; dostępne są wcześniejsze wyniki i obserwacje, bez zastępczego werdyktu."
            )
        if excluded:
            limitations.append(
                "Celowo pominięte etapy w tym wariancie badawczym: "
                + ", ".join(excluded)
                + "."
            )
        independent_seconds = sum(item["seconds"] for item in results.values())
        component_seconds = (
            self.parsing_seconds
            + (self.technical_seconds if include_technical else 0)
            + independent_seconds
            + final["seconds"]
        )
        return {
            "schema_version": schema,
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
            "stage_issues": issues,
            "limitations": limitations,
            "results": results,
            "final": final,
            "parsing_seconds": self.parsing_seconds,
            "technical_seconds": self.technical_seconds,
            "independent_seconds": independent_seconds,
            "final_seconds": final["seconds"],
            "component_seconds": component_seconds,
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


def analyze_multiagent(raw, *, reputation=False, progress=None):
    return prepare_eml(raw, reputation=reputation, progress=progress).multiagent()


def analyze_multiagent_text(subject, body, *, reputation=False, progress=None):
    return prepare_text(
        subject, body, reputation=reputation, progress=progress
    ).multiagent()
