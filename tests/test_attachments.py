import io
import json
import os
import subprocess
import unittest
import zipfile
from email.message import EmailMessage
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ai_email_security.analyzer import analyze
from ai_email_security.attachment_extraction import run_worker
from ai_email_security.attachment_worker import (
    CONTENT_NS,
    DOCX_CONTENT_TYPE,
    WORD_NS,
    ExtractionLimit,
    UnsupportedDocument,
    result,
    supported_content_types,
    validate_docx,
)
from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import read_eml
from ai_email_security.reputation import KEY_ENV
from tests.test_demo import VALID


def message_with_file(payload, name, mime):
    message = EmailMessage()
    message["Subject"] = "Topic"
    message.set_content("Ordinary message body")
    maintype, subtype = mime.split("/", 1)
    message.add_attachment(payload, maintype=maintype, subtype=subtype, filename=name)
    return message.as_bytes()


def pdf_fixture():
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 72 720 Td (Neutral PDF note.) Tj ET")
    page.replace_contents(content)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def docx_fixture(dtd=False):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            f'<Types xmlns="{CONTENT_NS}"><Override PartName="/word/document.xml" ContentType="{DOCX_CONTENT_TYPE}"/></Types>',
        )
        xml = f'<w:document xmlns:w="{WORD_NS}"><w:body><w:p><w:r><w:t>Neutralna treść dokumentu.</w:t></w:r></w:p></w:body></w:document>'
        archive.writestr(
            "word/document.xml", ("<!DOCTYPE document>" if dtd else "") + xml
        )
    return output.getvalue()


class AttachmentTests(unittest.TestCase):
    def test_actual_bounded_worker_extracts_supported_formats(self):
        fixtures = [
            ("Żółć i zwykła treść".encode("utf-8"), "notes.txt", "text/plain", "Żółć"),
            (pdf_fixture(), "notes.pdf", "application/pdf", "Neutral PDF note."),
            (
                docx_fixture(),
                "notes.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "Neutralna treść dokumentu.",
            ),
        ]
        for payload, name, mime, expected in fixtures:
            with self.subTest(name=name):
                mail = read_eml(message_with_file(payload, name, mime))
                item = mail["attachments"][0]
                self.assertEqual(
                    item["extraction"]["status"], "extracted", item["extraction"]
                )
                self.assertIn(expected, item["extracted_text"])
                self.assertNotIn(expected, mail["text"])

    def test_malformed_and_unsupported_documents_are_not_silently_extracted(self):
        for payload, name, mime in (
            (b"%PDF-1.4\nnot a document", "bad.pdf", "application/pdf"),
            (docx_fixture(dtd=True), "bad.docx", "application/zip"),
        ):
            item = read_eml(message_with_file(payload, name, mime))["attachments"][0]
            self.assertEqual(item["extraction"]["status"], "error")
            self.assertNotIn("extracted_text", item)
        with patch("ai_email_security.attachment_extraction.run_worker") as worker:
            item = read_eml(
                message_with_file(
                    b"ordinary fixture", "notes.exe", "application/octet-stream"
                )
            )["attachments"][0]
            self.assertEqual(item["extraction"]["status"], "unsupported")
            worker.assert_not_called()

    def test_document_work_budget_and_no_external_execution(self):
        with patch.dict(
            SETTINGS["attachments"], {"extract_chars": 20, "extract_total_chars": 20}
        ):
            item = read_eml(
                message_with_file(b"neutral text " * 20, "notes.txt", "text/plain")
            )["attachments"][0]
            self.assertEqual(item["extraction"]["status"], "partial")
            self.assertEqual(len(item["extracted_text"]), 20)
        with (
            patch.dict(SETTINGS["attachments"], {"extract_file_bytes": 5}),
            patch("ai_email_security.attachment_extraction.run_worker") as worker,
        ):
            item = read_eml(
                message_with_file(b"ordinary fixture", "notes.txt", "text/plain")
            )["attachments"][0]
            self.assertEqual(item["extraction"]["reason"], "file_limit")
            worker.assert_not_called()
        with (
            patch.dict(os.environ, {KEY_ENV: "private-key"}),
            patch(
                "ai_email_security.attachment_extraction.subprocess.run",
                side_effect=subprocess.TimeoutExpired("worker", 1),
            ) as worker,
        ):
            value = run_worker("text", b"ordinary fixture", 100)
            self.assertEqual(value["reason"], "timeout")
            args = worker.call_args.args[0]
            self.assertIn("ai_email_security.attachment_worker", args)
            self.assertNotIn("ordinary fixture", args)
            self.assertNotIn(KEY_ENV, worker.call_args.kwargs["env"])

    def test_zip_limits_are_checked_before_reading_any_member(self):
        archive = Mock()
        archive.infolist.return_value = [
            SimpleNamespace(
                filename="word/document.xml",
                file_size=SETTINGS["attachments"]["zip_uncompressed_bytes"] + 1,
                compress_size=100,
                flag_bits=0,
                compress_type=zipfile.ZIP_DEFLATED,
            )
        ]
        with self.assertRaises(ExtractionLimit):
            validate_docx(archive)
        archive.open.assert_not_called()

    def test_total_extracted_content_and_worker_count_are_bounded(self):
        message = EmailMessage()
        message["Subject"] = "Meeting"
        message.set_content("Ordinary message")
        for index in range(3):
            message.add_attachment(
                b"ordinary fixture note",
                maintype="text",
                subtype="plain",
                filename=f"note-{index}.txt",
            )
        message.add_attachment(
            b"ordinary inert bytes",
            maintype="application",
            subtype="octet-stream",
            filename="not-executed.exe",
        )

        def worker(kind, payload, maximum):
            return result("partial", "content_limit", "x" * maximum, True)

        with (
            patch.dict(
                SETTINGS["attachments"],
                {"extract_max_files": 2, "extract_total_chars": 5, "extract_chars": 4},
            ),
            patch(
                "ai_email_security.attachment_extraction.run_worker", side_effect=worker
            ) as run,
        ):
            attachments = read_eml(message.as_bytes())["attachments"]
        self.assertEqual(run.call_count, 2)
        self.assertEqual([call.args[2] for call in run.call_args_list], [4, 1])
        self.assertEqual(
            sum(len(item.get("extracted_text", "")) for item in attachments), 5
        )
        self.assertEqual(attachments[2]["extraction"]["status"], "limited")
        self.assertEqual(attachments[3]["extraction"]["status"], "unsupported")

    def test_worker_malformed_response_and_private_environment_are_not_trusted(self):
        malformed = result("extracted", text="x" * 11)
        with (
            patch.dict(
                os.environ, {KEY_ENV: "private-key", "UNRELATED_TOKEN": "private-token"}
            ),
            patch(
                "ai_email_security.attachment_extraction.subprocess.run",
                return_value=SimpleNamespace(
                    returncode=0, stdout=json.dumps(malformed).encode()
                ),
            ) as process,
        ):
            extracted = run_worker("text", b"ordinary note", 10)
        self.assertEqual(extracted["reason"], "invalid_worker_response")
        self.assertFalse(extracted["text"])
        self.assertNotIn(KEY_ENV, process.call_args.kwargs["env"])
        self.assertNotIn("UNRELATED_TOKEN", process.call_args.kwargs["env"])

    def test_content_types_are_depth_limited_and_ambiguous_names_rejected(self):
        xml = f'<Types xmlns="{CONTENT_NS}"><Group><Nested /></Group></Types>'.encode()
        with patch.dict(SETTINGS["attachments"], {"xml_depth": 2}):
            with self.assertRaises(ExtractionLimit):
                supported_content_types(xml)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("[Content_Types].xml", "ordinary")
            archive.writestr("word/document.xml", "ordinary")
            archive.writestr("word/Document.xml", "ordinary")
        with zipfile.ZipFile(io.BytesIO(output.getvalue())) as archive:
            with self.assertRaises(UnsupportedDocument):
                validate_docx(archive)

    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_extracted_text_reaches_only_local_model_data_not_technical_report(
        self, model
    ):
        report = analyze(
            message_with_file(b"PRIVATE ATTACHMENT TEXT", "notes.txt", "text/plain")
        )
        model_mail = model.call_args.args[0]
        self.assertIn(
            "PRIVATE ATTACHMENT TEXT", model_mail["attachments"][0]["extracted_text"]
        )
        self.assertNotIn("PRIVATE ATTACHMENT TEXT", str(report["technical"]))
