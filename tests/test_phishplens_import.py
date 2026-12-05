import io
import json
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import import_phishplens
from ai_email_security.artifacts import sha256_file
from ai_email_security.eml_reader import read_eml
from prepare_experiment import is_reviewed


def neutral_message(identity, *, attachment=False):
    message = EmailMessage()
    message["Subject"] = f"Fixture {identity}"
    message.set_content("Neutral test data for the import pipeline.")
    if attachment:
        message.add_attachment(
            b"Ordinary test note", maintype="text", subtype="plain", filename="note.txt"
        )
    return message.as_bytes()


def fixture_archive(*, unannotated=False):
    contents = {
        "university": (
            ("a", "ham", "en"),
            ("b", "spam", "en"),
            ("c", "phishing", "pl"),
            ("d", "ham", "fr"),
        ),
        "private": (("e", "ham", "pl"), ("f", "phishing", "en")),
        "crafted": (("g", "ham", "pl"),),
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for source, rows in contents.items():
            labels = ["file,classification,language"]
            for identity, label, language in rows:
                archive.writestr(
                    f"{source}/messages/{identity}.eml",
                    neutral_message(identity, attachment=identity == "a"),
                )
                labels.append(f"{identity}.eml,{label},{language}")
            archive.writestr(f"{source}/labels_{source}.csv", "\n".join(labels))
        if unannotated:
            archive.writestr("private/messages/extra.eml", neutral_message("extra"))
    return buffer.getvalue()


class PhishPLENSImportTests(unittest.TestCase):
    def test_import_keeps_origins_labels_and_languages_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "fixture.zip"
            path.write_bytes(fixture_archive())
            with (
                patch.object(import_phishplens, "ARCHIVE_BYTES", path.stat().st_size),
                patch.object(import_phishplens, "ARCHIVE_SHA256", sha256_file(path)),
                patch.object(import_phishplens, "project_path", return_value=root),
                patch("ai_email_security.attachment_extraction.run_worker") as worker,
            ):
                output = import_phishplens.import_release(path)
            worker.assert_not_called()
            manifest = json.loads(
                (output / "candidates-real-bilingual.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "audit_only")
            self.assertEqual(len(manifest["sources"]), 4)
            for spec in manifest["sources"]:
                self.assertFalse(spec["synthetic"])
                self.assertNotIn("crafted", spec["source"])
                self.assertFalse(is_reviewed(spec))
                self.assertEqual(sha256_file(output / spec["path"]), spec["sha256"])
            university = [
                json.loads(line)
                for line in (output / "university-en.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([row["label"] for row in university], [0, None])
            self.assertTrue(all(row["data_origin"] == "real" for row in university))
            crafted = json.loads(
                (output / "crafted-pl.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(crafted["data_origin"], "synthetic")
            self.assertEqual(crafted["generation_method"], "human_authored_controlled")
            audit = json.loads(
                (output / "import-audit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(audit["status"], "imported_not_approved")
            self.assertEqual(audit["actual_counts_by_source"]["university"], 4)
            self.assertEqual(audit["rejections"][0]["reason"], "language_out_of_scope")
            self.assertFalse((output / "manifest.json").exists())

    def test_rejects_unannotated_members_and_unverified_release(self):
        with ZipFile(io.BytesIO(fixture_archive(unannotated=True))) as archive:
            with self.assertRaisesRegex(ValueError, "Unannotated"):
                import_phishplens.read_release(archive)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.zip"
            path.write_bytes(fixture_archive())
            with self.assertRaisesRegex(ValueError, "reviewed PhishPLENS release"):
                import_phishplens.import_release(path)

    def test_text_only_parser_does_not_extract_attachment_content(self):
        with patch("ai_email_security.attachment_extraction.run_worker") as worker:
            mail = read_eml(
                neutral_message("attachment", attachment=True),
                extract_attachment_text=False,
            )
        worker.assert_not_called()
        self.assertEqual(mail["attachments"][0]["extraction"]["status"], "limited")
        self.assertEqual(
            mail["attachments"][0]["extraction"]["reason"],
            "content_extraction_disabled",
        )
        self.assertNotIn("extracted_text", mail["attachments"][0])
