from pathlib import Path

from ai_email_security.corpus_profiles import PROFILE_SCHEMA
from prepare_corpus import (
    approved_profile_manifest,
    assert_profile_disjoint,
    load_profile_split,
)
from prepare_experiment import approved_manifest, assert_disjoint, load_split
from prepare_development import DEVELOPMENT_SCHEMA, load_development_split


def approved_training_manifest(folder, profile=None):
    folder = Path(folder)
    return (
        approved_manifest(folder)
        if profile is None
        else approved_profile_manifest(folder, profile)
    )


def load_training_split(folder, manifest, name):
    if manifest.get("schema_version") == DEVELOPMENT_SCHEMA:
        return load_development_split(folder, manifest, name)
    reader = (
        load_profile_split
        if manifest.get("schema_version") == PROFILE_SCHEMA
        else load_split
    )
    return reader(folder, manifest, name)


def assert_training_disjoint(parts, manifest):
    check = (
        assert_profile_disjoint
        if manifest.get("schema_version") in (PROFILE_SCHEMA, DEVELOPMENT_SCHEMA)
        else assert_disjoint
    )
    check(parts)
