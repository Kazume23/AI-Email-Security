import json
import string
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ai_email_security.corpus_profiles import (
    add_provenance,
    profile_policy,
    profile_source_reviewed,
)
from build_corpus import template_groups
from ai_email_security.config import SETTINGS
from prepare_corpus import (
    approved_profile_manifest,
    assert_profile_disjoint,
    load_profile_split,
    prepare_profile,
)
from prepare_experiment import SPLITS, is_reviewed, normalize, sha256_file


def spec(**changes):
    return {
        "id": "fixture",
        "source": "fixture",
        "publisher_url": "https://example.invalid/research",
        "version": "test",
        "license": "fixture",
        "retrieved_at": "2026-12-02",
        "origin": "technical data",
        "label_definition": "neutral categories for tests",
        "review_reason": "technical fixture",
        "review_status": "accepted",
        "research_allowed": True,
        "language": "pl",
        "synthetic": False,
        **changes,
    }


class ProfileTests(unittest.TestCase):
    def test_bilingual_profile_splits_and_provenance_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sources = []
            for role, count, prefix in (
                ("development", 40, "dev"),
                ("independent", 4, "external"),
            ):
                path = root / f"{role}.jsonl"
                texts = [
                    f"{prefix}{lang}{string.ascii_lowercase[i // 26]}{string.ascii_lowercase[i % 26]}"
                    for lang in ("en", "pl")
                    for i in range(count)
                ]
                frame = pd.DataFrame(
                    {
                        "text": texts,
                        "label": [0, 1] * count,
                        "language": ["en"] * count + ["pl"] * count,
                        "template_id": texts,
                    }
                )
                frame.to_json(path, orient="records", lines=True)
                sources.append(
                    spec(
                        id=role,
                        source=role,
                        role=role,
                        path=path.name,
                        sha256=sha256_file(path),
                        language="multilingual",
                        synthetic=True,
                        generation_method="neutral fixture",
                        generator="fixture",
                    )
                )
            candidate_manifest = root / "sources.json"
            candidate_manifest.write_text(
                json.dumps({"sources": sources}), encoding="utf-8"
            )
            history = normalize(
                pd.DataFrame({"text": ["historical"], "label": [0]}), "old", "history"
            )
            with (
                patch.dict(
                    SETTINGS["experiment"],
                    {
                        "min_train_groups_per_class": 1,
                        "min_evaluation_groups_per_class": 1,
                    },
                ),
                patch("prepare_corpus.project_path", return_value=root),
                patch(
                    "prepare_corpus.historical_frames",
                    return_value=([history], {"fixture": "technical"}),
                ),
            ):
                audited = prepare_profile("synthetic_bilingual", candidate_manifest)
                self.assertFalse((audited / "manifest.json").exists())
                output = prepare_profile(
                    "synthetic_bilingual", candidate_manifest, audit_only=False
                )
                manifest = approved_profile_manifest(output, "synthetic_bilingual")
                parts = {
                    name: load_profile_split(output, manifest, name) for name in SPLITS
                }
                assert_profile_disjoint(parts)
                for part in parts.values():
                    self.assertEqual(set(part["language"]), {"en", "pl"})
                    self.assertEqual(set(part["data_origin"]), {"synthetic"})
                    self.assertEqual(
                        set(part["generation_method"]), {"neutral fixture"}
                    )
                with self.assertRaises(ValueError):
                    approved_profile_manifest(output, "real_bilingual")
                (output / "test.jsonl").write_text("changed", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_profile_split(output, manifest, "test")

    def test_existing_protocol_remains_english_real_only(self):
        self.assertFalse(is_reviewed(spec()))
        self.assertFalse(is_reviewed(spec(language="en", synthetic=True)))
        self.assertTrue(is_reviewed(spec(language="en")))
        self.assertTrue(profile_source_reviewed(spec(), profile_policy("real_pl")))
        self.assertFalse(
            profile_source_reviewed(spec(), profile_policy("synthetic_pl"))
        )
        self.assertFalse(
            profile_source_reviewed(
                spec(synthetic=True), profile_policy("synthetic_pl")
            )
        )

    def test_verified_language_and_origin_are_required(self):
        source = pd.DataFrame(
            {
                "text": ["Niebieskie koło", "Orange square"],
                "label": [0, 1],
                "language": ["pl", "en"],
            }
        )
        records = normalize(source, "source", "development")
        with self.assertRaises(ValueError):
            add_provenance(records, source, spec())
        add_provenance(records, source, spec(language="multilingual"))
        self.assertEqual(records["language"].tolist(), ["pl", "en"])
        self.assertEqual(set(records["data_origin"]), {"real"})
        with self.assertRaises(ValueError):
            add_provenance(
                records,
                source,
                spec(
                    language="multilingual", synthetic=True, generation_method="fixture"
                ),
            )
        source["template_id"] = ["family-1", "family-2"]
        add_provenance(
            records,
            source,
            spec(language="multilingual", synthetic=True, generation_method="fixture"),
        )
        self.assertEqual(records["template_id"].tolist(), ["family-1", "family-2"])
        self.assertEqual(set(records["data_origin"]), {"synthetic"})

    def test_unicode_groups_and_declared_families_join_across_languages(self):
        texts = pd.Series(
            ["Żółć i książka", "Łódź i książka", "Blue paper", "Green tree"]
        )
        campaigns = pd.Series(["", "campaign", "", "campaign"])
        families = pd.Series(["family", "", "family", ""])
        groups = template_groups(texts, campaigns, families=families, unicode_text=True)
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(groups[1], groups[3])
        self.assertNotEqual(groups[0], groups[1])
