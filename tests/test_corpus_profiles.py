import unittest

import pandas as pd

from ai_email_security.corpus_profiles import (
    add_provenance,
    profile_policy,
    profile_source_reviewed,
)
from build_corpus import template_groups
from prepare_experiment import is_reviewed, normalize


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
