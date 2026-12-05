import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("EMAIL_SECURITY_CONFIG", ROOT / "config.toml"))
with CONFIG_PATH.open("rb") as source:
    SETTINGS = tomllib.load(source)


def project_path(key):
    path = Path(SETTINGS["paths"][key])
    return path if path.is_absolute() else ROOT / path


MODEL_CACHE_DEFAULTS = {"keras": 3, "xgboost": 2}
MAX_CACHED_BUNDLES = 8


def model_cache_size(engine):
    value = SETTINGS.get(engine, {}).get("cache_bundles", MODEL_CACHE_DEFAULTS[engine])
    if type(value) is not int or not 1 <= value <= MAX_CACHED_BUNDLES:
        raise ValueError("Invalid bounded classifier cache size")
    return value
