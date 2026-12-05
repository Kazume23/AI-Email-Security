import hashlib
import json
import re
from pathlib import Path

from .analyzer import ENGINES
from .comparison import INPUT_PROFILES
from .ollama_client import SCHEMA_SHA256
from .qwen_prompts import ROLE_PROMPTS


CONFIG_SCHEMA = "email-research-config-v1"
MAX_CONFIGURATIONS = 20
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}")


def valid_identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def standalone_configuration(value):
    if set(value) - {"id", "kind", "engine", "input_profile", "bundle_id"}:
        raise ValueError("Unexpected standalone configuration fields")
    engine, profile = value.get("engine"), value.get("input_profile")
    bundle = value.get("bundle_id")
    if (
        not isinstance(engine, str)
        or engine not in ENGINES
        or profile not in INPUT_PROFILES
    ):
        raise ValueError("Invalid standalone engine or input profile")
    if ENGINES[engine].get("selectable_bundle"):
        if (
            not valid_identifier(bundle)
            or bundle == "current"
            or profile != "subject_body"
        ):
            raise ValueError(
                "Text classifiers require a fixed bundle and subject_body profile"
            )
    elif bundle is not None:
        raise ValueError("Qwen does not use a local classifier bundle")
    return {
        "id": value["id"],
        "kind": "standalone",
        "engine": engine,
        "input_profile": profile,
        "bundle_id": bundle,
    }


def layered_configuration(value):
    profile, bundles = value.get("input_profile"), value.get("bundles")
    if (
        set(value) - {"id", "kind", "engine", "input_profile", "bundles"}
        or value.get("engine", "qwen") != "qwen"
        or profile not in INPUT_PROFILES
        or not isinstance(bundles, dict)
        or set(bundles) - {"keras", "xgboost"}
        or any(
            not valid_identifier(bundle) or bundle == "current"
            for bundle in bundles.values()
        )
    ):
        raise ValueError(
            "Invalid layered configuration; choose fixed classifier bundles"
        )
    return {
        "id": value["id"],
        "kind": "layered",
        "engine": "qwen",
        "input_profile": profile,
        "bundles": {
            engine: bundles[engine]
            for engine in ("keras", "xgboost")
            if engine in bundles
        },
    }


def multiagent_configuration(value):
    if (
        set(value) - {"id", "kind", "engine", "input_profile"}
        or value.get("engine", "qwen") != "qwen"
        or value.get("input_profile") != "existing_systems"
    ):
        raise ValueError(
            "Multiagent configuration requires the full available representation"
        )
    return {
        "id": value["id"],
        "kind": "multiagent",
        "engine": "qwen",
        "input_profile": "existing_systems",
    }


def validate_configurations(values):
    if (
        not isinstance(values, (list, tuple))
        or not 1 <= len(values) <= MAX_CONFIGURATIONS
    ):
        raise ValueError("Invalid number of research configurations")
    configurations = []
    seen = set()
    signatures = set()
    for value in values:
        if not isinstance(value, dict) or not valid_identifier(value.get("id")):
            raise ValueError("Each configuration requires a public, unique ID")
        if value["id"] in seen:
            raise ValueError("Duplicate ID or unsupported configuration kind")
        kind = value.get("kind")
        if kind == "standalone":
            config = standalone_configuration(value)
        elif kind == "layered":
            config = layered_configuration(value)
        elif kind == "multiagent":
            config = multiagent_configuration(value)
        else:
            raise ValueError("Unsupported configuration kind")
        signature = json.dumps(
            {key: item for key, item in config.items() if key != "id"}, sort_keys=True
        )
        if signature in signatures:
            raise ValueError("Duplicate configuration")
        signatures.add(signature)
        seen.add(config["id"])
        configurations.append(config)
    return configurations


def read_configurations(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "configurations"}
        or value["schema_version"] != CONFIG_SCHEMA
    ):
        raise ValueError("Invalid experiment configuration schema")
    return validate_configurations(value["configurations"])


def uses_qwen(configurations):
    return any(config["engine"] == "qwen" for config in configurations)


def model_dependencies(configurations):
    dependencies = {}
    for config in configurations:
        if config["kind"] == "layered":
            bundles = config["bundles"]
        elif config.get("bundle_id"):
            bundles = {config["engine"]: config["bundle_id"]}
        else:
            bundles = {}
        for engine, bundle in bundles.items():
            dependencies[(engine, bundle)] = None
    return tuple(dependencies)


def configuration_roles(configurations):
    roles = set()
    for config in configurations:
        if config["kind"] == "layered":
            roles.update(("independent", "final"))
        elif config["kind"] == "multiagent":
            roles.update(("social", "technical", "verifier"))
        elif config["engine"] == "qwen":
            roles.add("independent")
    return tuple(role for role in ROLE_PROMPTS if role in roles)


def input_description(config):
    profile = config["input_profile"]
    if config["kind"] == "layered":
        return (
            "layered_full" if profile == "existing_systems" else "layered_subject_body"
        )
    if config["kind"] == "multiagent":
        return "agent_verifier"
    return (
        ENGINES[config["engine"]]["input"]
        if profile == "existing_systems"
        else "subject_body"
    )


def engine_order(configurations):
    engines = {}
    for config in configurations:
        if config["kind"] == "layered":
            engines.update({engine: None for engine in config["bundles"]})
        engines[config["engine"]] = None
    return list(engines)


def prompt_records(roles):
    return {
        "schema_sha256": SCHEMA_SHA256,
        "roles": {
            role: {
                "system": ROLE_PROMPTS[role],
                "sha256": hashlib.sha256(
                    ROLE_PROMPTS[role].encode("utf-8")
                ).hexdigest(),
            }
            for role in roles
        },
    }


def configuration_metadata(configurations):
    roles = configuration_roles(configurations)
    return {
        "configurations": configurations,
        "configuration_order": [config["id"] for config in configurations],
        "input_profiles": {
            config["id"]: input_description(config) for config in configurations
        },
        "engine_order": engine_order(configurations),
        "comparison_scope": "named_configurations",
        "system_prompts": prompt_records(roles) if roles else None,
    }
