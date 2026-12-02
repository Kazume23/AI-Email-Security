import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from prepare_experiment import (
    approved_manifest,
    assert_disjoint,
    filter_groups,
    group_all,
    load_candidates,
    normalize,
    split_corpus,
)


def records(texts, labels, source, role, campaigns=None):
    frame = pd.DataFrame({"text": texts, "label": labels})
    if campaigns is not None:
        frame["campaign"] = campaigns
    return normalize(frame, source, role)


class CorpusTests(unittest.TestCase):
    def test_conflicting_historical_groups_still_exclude_candidates(self):
        old = records(
            ["Quarterly meeting schedule", "Prior document"],
            [0, None],
            "old",
            "history",
            ["campaign-a", ""],
        )
        development = records(
            ["QUARTERLY MEETING SCHEDULE", "Different document", "Prior document"],
            [1, 0, 0],
            "development",
            "development",
            ["", "campaign-a", ""],
        )
        external = records(
            ["Different document", "Fresh external record"],
            [0, 1],
            "held-out",
            "independent",
        )
        grouped = group_all([old, development, external])
        _, new, independent, audit = filter_groups(grouped)
        self.assertTrue(new.empty)
        self.assertEqual(independent["text"].tolist(), ["Fresh external record"])
        self.assertEqual(audit["conflicting_groups"], 1)
        self.assertEqual(audit["historical_overlap_rows"], 4)

    def test_equal_template_and_campaign_are_groups(self):
        data = records(
            [
                "Report number 12 is ready.",
                "Report number 25 is ready.",
                "Unrelated garden plans",
                "Independent topic",
            ],
            [0, 0, 0, None],
            "source",
            "development",
            ["", "shared", "shared", ""],
        )
        grouped = group_all([data])
        self.assertEqual(grouped.iloc[:3]["group"].nunique(), 1)
        self.assertNotEqual(grouped.iloc[0]["group"], grouped.iloc[3]["group"])
        _, valid, _, _ = filter_groups(grouped)
        self.assertNotIn("Independent topic", valid["text"].tolist())

    def test_split_final_groups_and_digests_are_disjoint(self):
        words = [
            "apple",
            "banana",
            "citrus",
            "date",
            "elderberry",
            "fig",
            "grape",
            "hazelnut",
            "iris",
            "juniper",
            "kiwi",
            "lime",
            "mango",
            "nectarine",
            "olive",
            "peach",
            "quince",
            "raspberry",
            "strawberry",
            "tangerine",
            "violet",
            "walnut",
            "xenia",
            "yam",
            "zinnia",
            "amber",
            "bronze",
            "copper",
            "diamond",
            "emerald",
            "flint",
            "gold",
            "helium",
            "iodine",
            "jade",
            "krypton",
            "lithium",
            "mica",
            "nickel",
            "opal",
        ]
        development = records(words, [0, 1] * 20, "dev", "development")
        external = records(["teacher", "carpenter"], [0, 1], "test", "independent")
        combined = group_all([development, external])
        legacy, new, independent, _ = filter_groups(combined)
        parts = split_corpus(
            legacy,
            new,
            independent,
            new,
            {"min_train_groups_per_class": 1, "min_evaluation_groups_per_class": 1},
        )
        assert_disjoint(parts)
        for frame in parts.values():
            self.assertEqual(set(frame["label"]), {0, 1})
        with self.assertRaises(ValueError):
            assert_disjoint({"train": parts["train"], "test": parts["train"]})

    def test_source_checks_and_unapproved_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "manifest.json").write_text(json.dumps({"status": "audit_only"}))
            with self.assertRaises(ValueError):
                approved_manifest(folder)
            candidate = folder / "candidate.jsonl"
            candidate.write_text('{"text":"Sample","label":0}\n')
            spec = {
                "id": "test",
                "source": "test",
                "role": "development",
                "path": candidate.name,
                "sha256": "bad",
            }
            with self.assertRaises(ValueError):
                load_candidates([spec], folder)
