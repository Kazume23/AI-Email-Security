import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ai_email_security.artifacts import sha256_file
from import_benign_corpora import (
    read_panza,
    select_meajor,
    select_polish,
    source_entry,
    verified_rows,
)


class BenignCorpusTests(unittest.TestCase):
    def test_panza_joined_objects_can_be_recovered_and_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joined.jsonl"
            path.write_text('{"a": 1}{"a": 2}\n', encoding="utf-8")
            checksum = sha256_file(path)
            with self.assertRaises(json.JSONDecodeError):
                list(verified_rows(path, checksum))
            repairs = Counter()
            self.assertEqual(
                list(verified_rows(path, checksum, joined_lines=repairs)),
                [{"a": 1}, {"a": 2}],
            )
            self.assertEqual(repairs["recovered_joined_jsonl_lines"], 1)

    def test_panza_checks_release_and_preserves_subject(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "david" / "train.jsonl"
            path.parent.mkdir()
            path.write_text(
                json.dumps(
                    {"subject": "Meeting", "email": "The meeting begins tomorrow."}
                )
                + "\n"
                + json.dumps({"subject": "Empty", "email": ""})
                + "\n",
                encoding="utf-8",
            )
            checksum = sha256_file(path)
            with patch(
                "import_benign_corpora.PANZA_FILES", {"david/train.jsonl": checksum}
            ):
                records, audit = read_panza(Path(folder))
                self.assertEqual(audit["input_by_donor"], {"david": 2})
                self.assertEqual(len(records["panza-david"]), 1)
                row = records["panza-david"][0]
                self.assertEqual(row["label"], 0)
                self.assertEqual(row["text"], "Meeting The meeting begins tomorrow.")
                path.write_text("{}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    list(verified_rows(path, checksum))

    def test_meajor_only_benign_and_no_conflicting_digest(self):
        frame = pd.DataFrame(
            [
                ("trec5", "en", 0, "Schedule", "The workshop will start at noon."),
                ("trec5", "en", 1, "Schedule", "The workshop will start at noon."),
                ("trec5", "en", 0, "Agenda", "The meeting agenda is ready."),
                ("trec6", "en", 0, "Agenda", "The meeting agenda is ready."),
                ("trec6", "en", 0, "Library", "Library hours change next week."),
                ("trec6", "pl", 0, "Zajęcia", "Spotkanie odbędzie się w środę."),
                ("trec7", "en", 1, "Notice", "An unverified positive class example."),
                ("other", "en", 0, "Other", "Unknown provenance is excluded."),
            ],
            columns=["source", "language", "label", "subject", "body"],
        )
        records, audit = select_meajor(frame, limit=1)
        self.assertEqual(audit["conflicting_ham_rows"], 1)
        self.assertEqual(audit["duplicate_ham_rows"], 1)
        self.assertEqual(sum(map(len, records.values())), 2)
        self.assertTrue(
            all(row["label"] == 0 for rows in records.values() for row in rows)
        )

    def test_polish_formal_only_and_prompt_not_used_as_model_input(self):
        row = {
            "id": "example",
            "category": "email_formal",
            "domain": "education",
            "judge": {"fluency": 5, "task": 5, "loop": False},
            "messages": [
                {"role": "user", "content": "Write a message about a lecture."},
                {
                    "role": "assistant",
                    "content": "Dzień dobry, wykład rozpocznie się o jedenastej.",
                },
            ],
        }
        records, audit = select_polish(
            [
                row,
                {**row, "id": "not-email", "category": "summarize"},
                {**row, "id": "bad", "judge": {"fluency": 2}},
            ]
        )
        self.assertEqual(audit["formal_email_rows"], 2)
        self.assertEqual(len(records["polish-sft-formal"]), 1)
        result = records["polish-sft-formal"][0]
        self.assertEqual(result["language"], "pl")
        self.assertEqual(result["label"], 0)
        self.assertNotIn("Write a message", result["text"])
        self.assertTrue(result["template_id"].startswith("polish-sft:"))

    def test_supplement_never_approved_as_independent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            for source, synthetic in (
                ("panza-david", False),
                ("meajor-trec5", False),
                ("polish-sft-formal", True),
            ):
                spec = source_entry(source, path, "2026-12-05")
                self.assertEqual(spec["synthetic"], synthetic)
                self.assertEqual(spec["review_status"], "development_only")
                self.assertTrue(spec["training_only"])
                self.assertEqual(spec["role"], "development")
