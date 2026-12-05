import argparse
import hashlib
from pathlib import Path

import pandas as pd

from ai_email_security.artifacts import identifier, read_json, sha256_file, write_json
from ai_email_security.config import SETTINGS, project_path
from ai_email_security.corpus_profiles import add_provenance
from ai_email_security.text_features import PREPROCESSING_VERSION
from build_corpus import template_groups
from prepare_corpus import (
    PROFILE_FIELDS,
    assert_profile_disjoint,
    describe_profile,
    profile_grouping,
)
from prepare_data import grouped_folds
from prepare_experiment import (
    filter_groups,
    group_counts,
    historical_frames,
    load_candidates,
    verified_split,
    verify_file,
)


DEVELOPMENT_SCHEMA = "classifier-development-v1"
DEVELOPMENT_PROFILE = "development_bilingual"
DEVELOPMENT_SPLITS = ("train", "validation")
LEGACY_CANDIDATE = "legacy-training"
COLLECTED_SOURCES = {
    f"phishplens-{source}-{language}"
    for source in ("university", "private")
    for language in ("en", "pl")
}
SUPPLEMENTAL_SOURCES = {
    "panza-david",
    "panza-isabel",
    "panza-marcus",
    "meajor-trec5",
    "meajor-trec6",
    "meajor-trec7",
    "polish-sft-formal",
}


def development_policy():
    return {
        "languages": ["en", "pl"],
        "data_origin": "mixed",
        "seed": SETTINGS["training"]["seed"],
        "validation_folds": 4,
        "validation_source": "collected_phishplens",
        "minimum_training_groups_per_class_language": 10,
        "minimum_validation_groups_per_class_language": 5,
        "training_balance": "one_representative_per_group_language_and_equal_classes",
        "purpose": "development_only_no_final_test_or_independent_evaluation",
    }


def check_sources(specs, *, paths_required=False):
    if not isinstance(specs, list) or not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("Invalid development source list")
    expected = COLLECTED_SOURCES | SUPPLEMENTAL_SOURCES
    if len(specs) != len(expected) or {spec.get("id") for spec in specs} != expected:
        raise ValueError("Development corpus requires all curated sources")
    for spec in specs:
        source_id = spec["id"]
        collected = source_id in COLLECTED_SOURCES
        synthetic = source_id == "polish-sft-formal"
        language = (
            source_id.rsplit("-", 1)[-1] if collected else "pl" if synthetic else "en"
        )
        if (
            spec.get("source")
            != (source_id.rsplit("-", 1)[0] if collected else source_id)
            or spec.get("language") != language
            or spec.get("synthetic") is not synthetic
            or spec.get("role") != "development"
            or spec.get("research_allowed") is not True
            or spec.get("review_status")
            != ("pending" if collected else "development_only")
            or spec.get("training_only", False) is not (not collected)
        ):
            raise ValueError("Invalid development source provenance")
        if paths_required and (
            not isinstance(spec.get("path"), str)
            or Path(spec["path"]).name != spec["path"]
        ):
            raise ValueError("Records must belong to their import folder")


def load_inputs(collected_manifest, supplemental_manifest):
    collected = read_json(collected_manifest)
    supplemental = read_json(supplemental_manifest)
    if (
        collected.get("status") != "audit_only"
        or supplemental.get("status") != "development_only"
    ):
        raise ValueError("Invalid development input status")
    if {spec.get("id") for spec in collected["sources"]} != COLLECTED_SOURCES or {
        spec.get("id") for spec in supplemental["sources"]
    } != SUPPLEMENTAL_SOURCES:
        raise ValueError("Collected and supplemental inputs must stay separate")
    specs = collected["sources"] + supplemental["sources"]
    check_sources(specs, paths_required=True)
    collected_frames, collected_hashes, _ = load_candidates(
        collected["sources"], collected_manifest.parent, enrich=add_provenance
    )
    supplemental_frames, supplemental_hashes, _ = load_candidates(
        supplemental["sources"], supplemental_manifest.parent, enrich=add_provenance
    )
    if not all(frame["label"].eq(0).all() for frame in supplemental_frames):
        raise ValueError("Supplemental sources must contain only benign records")
    return (
        specs,
        collected_frames + supplemental_frames,
        {**collected_hashes, **supplemental_hashes},
    )


def describe_development(frame):
    return {
        **describe_profile(frame),
        "by_origin": {
            origin: describe_profile(part)
            for origin, part in frame.groupby("data_origin")
        },
    }


def validate_split(frame, name):
    policy = development_policy()
    if name not in DEVELOPMENT_SPLITS or set(frame["language"]) != set(
        policy["languages"]
    ):
        raise ValueError("Development split requires both languages")
    if not frame["data_origin"].isin(["real", "synthetic"]).all():
        raise ValueError("Invalid development data origin")
    if not frame.loc[frame["data_origin"] == "synthetic", "label"].eq(0).all():
        raise ValueError("Only benign synthetic supplementation is permitted")
    training = name == "train"
    if not training and (
        not frame["data_origin"].eq("real").all()
        or not frame["candidate"].isin(COLLECTED_SOURCES).all()
    ):
        raise ValueError("Validation requires collected real PhishPLENS mail")
    minimum = policy[
        f"minimum_{'training' if training else 'validation'}_groups_per_class_language"
    ]
    for _, subset in frame.groupby("language"):
        counts = group_counts(subset)
        if min(counts.values()) < minimum:
            raise ValueError(f"Insufficient development groups in {name}: {counts}")
        if training and (
            counts["0"] != counts["1"] or subset["group"].duplicated().any()
        ):
            raise ValueError(
                "Training must balance groups and use one representative per language"
            )


def balanced_training(pool):
    ranked = pool.assign(
        priority=(~pool["candidate"].isin(COLLECTED_SOURCES)).astype(int)
    )
    representatives = (
        ranked.sort_values(["priority", "digest"])
        .drop_duplicates(["group", "language"])
        .copy()
    )
    quotas = (
        representatives.groupby(["language", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
        .min(axis=1)
    )
    representatives["source_rank"] = representatives.groupby(
        ["language", "label", "source"]
    ).cumcount()
    representatives = representatives.sort_values(
        ["language", "label", "priority", "source_rank", "digest"]
    )
    ranks = representatives.groupby(["language", "label"]).cumcount()
    return representatives[ranks < representatives["language"].map(quotas)].drop(
        columns=["priority", "source_rank"]
    )


def partition_development(legacy, eligible):
    collected = eligible[eligible["candidate"].isin(COLLECTED_SOURCES)]
    policy = development_policy()
    strata = collected["language"] + ":" + collected["label"].astype(str)
    folds = grouped_folds(collected, policy["validation_folds"], policy["seed"], strata)
    validation = collected[folds == 0]
    development_train = eligible[~eligible["group"].isin(validation["group"])]
    pool = pd.concat([legacy, development_train], ignore_index=True)
    parts = {"train": balanced_training(pool), "validation": validation}
    for name, frame in parts.items():
        validate_split(frame, name)
    assert_profile_disjoint(parts)
    return parts, describe_development(pool)


def prepare_development(collected_manifest, supplemental_manifest):
    collected_manifest, supplemental_manifest = map(
        Path, (collected_manifest, supplemental_manifest)
    )
    specs, candidates, candidate_hashes = load_inputs(
        collected_manifest, supplemental_manifest
    )
    history, historical_hashes = historical_frames(project_path("data"))
    history = [
        frame.assign(
            language="en",
            data_origin="real",
            template_id="",
            generator="",
            generation_method="",
            candidate=LEGACY_CANDIDATE,
        )
        for frame in history
    ]
    combined = pd.concat(history + candidates, ignore_index=True)
    combined["group"] = template_groups(
        combined["text"],
        combined["campaign"],
        families=combined["template_id"],
        unicode_text=True,
    )
    legacy, eligible, _, checks = filter_groups(combined)
    parts, pool = partition_development(legacy, eligible)
    input_hashes = {
        "collected": sha256_file(collected_manifest),
        "supplemental": sha256_file(supplemental_manifest),
    }
    source_sha256 = hashlib.sha256(
        ":".join(input_hashes.values()).encode("ascii")
    ).hexdigest()
    output = project_path("data") / "development" / identifier()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": DEVELOPMENT_SCHEMA,
        "status": "development_only",
        "profile": DEVELOPMENT_PROFILE,
        "policy": development_policy(),
        "grouping": profile_grouping(),
        "preprocessing": PREPROCESSING_VERSION,
        "source_sha256": source_sha256,
        "input_hashes": input_hashes,
        "historical_hashes": historical_hashes,
        "candidate_hashes": candidate_hashes,
        "sources": [
            {key: value for key, value in spec.items() if key != "path"}
            for spec in specs
        ],
        "splits": {},
    }
    for name, frame in parts.items():
        path = output / f"{name}.jsonl"
        frame[list(PROFILE_FIELDS)].to_json(
            path, orient="records", lines=True, force_ascii=False
        )
        manifest["splits"][name] = {
            **describe_development(frame),
            "sha256": sha256_file(path),
        }
    audit = {
        **manifest,
        "eligible_new": describe_development(eligible),
        "training_pool": pool,
        **checks,
    }
    audit_path = output / "audit.json"
    write_json(audit_path, audit)
    manifest["audit_sha256"] = sha256_file(audit_path)
    write_json(output / "manifest.json", manifest)
    print("Development corpus:", output)
    return output


def development_manifest(folder):
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    if (
        manifest.get("schema_version") != DEVELOPMENT_SCHEMA
        or manifest.get("status") != "development_only"
        or manifest.get("profile") != DEVELOPMENT_PROFILE
        or manifest.get("policy") != development_policy()
        or manifest.get("grouping") != profile_grouping()
        or manifest.get("preprocessing") != PREPROCESSING_VERSION
        or set(manifest.get("splits", {})) != set(DEVELOPMENT_SPLITS)
    ):
        raise ValueError("Expected a separate development-only corpus")
    check_sources(manifest.get("sources"))
    if {spec["id"]: spec["sha256"] for spec in manifest["sources"]} != manifest.get(
        "candidate_hashes"
    ):
        raise ValueError("Development source hashes do not match manifest")
    audit_path = folder / "audit.json"
    verify_file(audit_path, manifest["audit_sha256"])
    audit = read_json(audit_path)
    if any(
        audit.get(key) != value
        for key, value in manifest.items()
        if key != "audit_sha256"
    ):
        raise ValueError("Development audit does not match manifest")
    return manifest


def load_development_split(folder, manifest, name):
    if name not in DEVELOPMENT_SPLITS:
        raise ValueError("Development corpus has no final or independent test")
    frame = verified_split(Path(folder), manifest, name, PROFILE_FIELDS)
    for key in ("template_id", "generator", "generation_method"):
        frame[key] = frame[key].fillna("")
    validate_split(frame, name)
    specs = {spec["id"]: spec for spec in manifest["sources"]}
    for source_id, part in frame.groupby("candidate", dropna=False):
        if source_id == LEGACY_CANDIDATE:
            if (
                name != "train"
                or not part["origin"].eq("legacy_train").all()
                or not part["language"].eq("en").all()
                or not part["data_origin"].eq("real").all()
            ):
                raise ValueError("Invalid legacy training provenance")
            continue
        spec = specs.get(source_id)
        if (
            spec is None
            or not part["source"].eq(spec["source"]).all()
            or not part["origin"].eq("development").all()
            or not part["language"].eq(spec["language"]).all()
            or not part["data_origin"]
            .eq("synthetic" if spec["synthetic"] else "real")
            .all()
            or (source_id in SUPPLEMENTAL_SOURCES and not part["label"].eq(0).all())
        ):
            raise ValueError("Invalid supplemental or collected provenance")
        expected = part.copy()
        add_provenance(expected, part, spec)
        if not expected[list(PROFILE_FIELDS)].equals(part[list(PROFILE_FIELDS)]):
            raise ValueError("Development record provenance changed")
    if describe_development(frame) != {
        key: value for key, value in manifest["splits"][name].items() if key != "sha256"
    }:
        raise ValueError("Development distribution differs from manifest")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare a development-only corpus with supplemental benign data"
    )
    parser.add_argument("--phishplens", required=True, type=Path)
    parser.add_argument("--supplement", required=True, type=Path)
    args = parser.parse_args()
    prepare_development(args.phishplens, args.supplement)
