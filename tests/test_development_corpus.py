import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ai_email_security.artifacts import sha256_file, write_json
from ai_email_security.text_features import PREPROCESSING_VERSION
from prepare_corpus import PROFILE_FIELDS, assert_profile_disjoint, profile_grouping
from prepare_data import text_digest
from prepare_development import (
    COLLECTED_SOURCES,
    DEVELOPMENT_PROFILE,
    DEVELOPMENT_SCHEMA,
    LEGACY_CANDIDATE,
    SUPPLEMENTAL_SOURCES,
    check_sources,
    describe_development,
    development_manifest,
    development_policy,
    load_development_split,
    partition_development,
    validate_split,
)
from prepare_experiment import approved_manifest, group_counts


def curated_specs():
    specs = []
    for candidate in sorted(COLLECTED_SOURCES | SUPPLEMENTAL_SOURCES):
        collected = candidate in COLLECTED_SOURCES
        synthetic = candidate == "polish-sft-formal"
        specs.append(
            {
                "id": candidate,
                "source": candidate.rsplit("-", 1)[0] if collected else candidate,
                "language": candidate.rsplit("-", 1)[-1]
                if collected
                else "pl"
                if synthetic
                else "en",
                "synthetic": synthetic,
                "training_only": not collected,
                "role": "development",
                "research_allowed": True,
                "review_status": "pending" if collected else "development_only",
                "sha256": "a" * 64,
            }
        )
    return specs


def fixture_row(index, label, language, candidate, group=None):
    text = f"Neutral fixture for partition testing {index}."
    legacy = candidate == LEGACY_CANDIDATE
    synthetic = candidate == "polish-sft-formal"
    return {
        "text": text,
        "label": label,
        "group": group or str(index),
        "digest": text_digest(text),
        "source": "legacy-fixture"
        if legacy
        else candidate.rsplit("-", 1)[0]
        if candidate in COLLECTED_SOURCES
        else candidate,
        "campaign": "",
        "category": "",
        "origin": "legacy_train" if legacy else "development",
        "candidate": candidate,
        "language": language,
        "data_origin": "synthetic" if synthetic else "real",
        "template_id": str(index) if synthetic else "",
        "generator": "test" if synthetic else "",
        "generation_method": "test" if synthetic else "",
    }


def fixture_frames():
    collected = [
        fixture_row(
            f"collected-{language}-{label}-{index}",
            label,
            language,
            f"phishplens-private-{language}",
        )
        for language in ("en", "pl")
        for label in (0, 1)
        for index in range(32)
    ]
    supplements = [
        fixture_row(
            f"synthetic-{index}",
            0,
            "pl",
            "polish-sft-formal",
            group=collected[index]["group"] if index < 4 else None,
        )
        for index in range(20)
    ]
    supplements.extend(
        fixture_row(f"donated-{index}", 0, "en", "panza-david") for index in range(20)
    )
    legacy = pd.DataFrame(
        [
            fixture_row("legacy-0", 0, "en", LEGACY_CANDIDATE),
            fixture_row("legacy-1", 1, "en", LEGACY_CANDIDATE),
        ]
    )
    return legacy, pd.DataFrame(collected + supplements)


class DevelopmentCorpusTests(unittest.TestCase):
    def test_partition_is_balanced_and_validation_is_real(self):
        legacy, eligible = fixture_frames()
        parts, _ = partition_development(legacy, eligible)
        assert_profile_disjoint(parts)
        for _, subset in parts["train"].groupby("language"):
            counts = group_counts(subset)
            self.assertEqual(counts["0"], counts["1"])
            self.assertFalse(subset["group"].duplicated().any())
        self.assertTrue(parts["validation"]["candidate"].isin(COLLECTED_SOURCES).all())
        self.assertTrue(parts["validation"]["data_origin"].eq("real").all())

    def test_validation_cannot_contain_synthetic_or_supplemental_rows(self):
        legacy, eligible = fixture_frames()
        parts, _ = partition_development(legacy, eligible)
        altered = parts["validation"].copy()
        altered.iloc[0, altered.columns.get_loc("candidate")] = "panza-david"
        with self.assertRaisesRegex(ValueError, "Validation requires"):
            validate_split(altered, "validation")
        altered = parts["train"].copy()
        altered.iloc[0, altered.columns.get_loc("data_origin")] = "synthetic"
        altered.iloc[0, altered.columns.get_loc("label")] = 1
        with self.assertRaisesRegex(ValueError, "Only benign"):
            validate_split(altered, "train")

    def test_development_source_role_is_explicit(self):
        specs = curated_specs()
        check_sources(specs)
        specs[0]["role"] = "independent"
        with self.assertRaisesRegex(ValueError, "provenance"):
            check_sources(specs)

    def test_manifest_and_splits_are_verified_without_research_approval(self):
        legacy, eligible = fixture_frames()
        parts, _ = partition_development(legacy, eligible)
        specs = curated_specs()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            manifest = {
                "schema_version": DEVELOPMENT_SCHEMA,
                "status": "development_only",
                "profile": DEVELOPMENT_PROFILE,
                "policy": development_policy(),
                "grouping": profile_grouping(),
                "preprocessing": PREPROCESSING_VERSION,
                "sources": specs,
                "candidate_hashes": {spec["id"]: spec["sha256"] for spec in specs},
                "splits": {},
            }
            for name, frame in parts.items():
                path = folder / f"{name}.jsonl"
                frame[list(PROFILE_FIELDS)].to_json(
                    path, orient="records", lines=True, force_ascii=False
                )
                manifest["splits"][name] = {
                    **describe_development(frame),
                    "sha256": sha256_file(path),
                }
            audit = folder / "audit.json"
            write_json(audit, manifest)
            manifest["audit_sha256"] = sha256_file(audit)
            write_json(folder / "manifest.json", manifest)
            verified = development_manifest(folder)
            for name in parts:
                self.assertEqual(
                    len(load_development_split(folder, verified, name)),
                    len(parts[name]),
                )
            with self.assertRaisesRegex(ValueError, "no final"):
                load_development_split(folder, verified, "independent")
            with self.assertRaisesRegex(ValueError, "not approved"):
                approved_manifest(folder)
            with (folder / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"text": "Modified"}) + "\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_development_split(folder, verified, "train")
