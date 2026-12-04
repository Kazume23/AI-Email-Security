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
        if value["id"] in seen or value.get("kind") != "standalone":
            raise ValueError("Duplicate ID or unsupported configuration kind")
        config = standalone_configuration(value)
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
    return {
        "configurations": configurations,
        "configuration_order": [config["id"] for config in configurations],
        "input_profiles": {
            config["id"]: ENGINES[config["engine"]]["input"]
            if config["input_profile"] == "existing_systems"
            else "subject_body"
            for config in configurations
        },
        "engine_order": list(
            dict.fromkeys(config["engine"] for config in configurations)
        ),
        "comparison_scope": "named_configurations",
        "system_prompts": prompt_records(("independent",))
        if uses_qwen(configurations)
        else None,
    }
