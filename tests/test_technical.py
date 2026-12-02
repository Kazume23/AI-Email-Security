import hashlib
import unittest
from email.message import EmailMessage
from unittest.mock import patch

from ai_email_security.eml_reader import read_eml, read_text
from ai_email_security.rules import inspect_technical
from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import InputError
from ai_email_security.url_analysis import suffix_extractor


class TechnicalTests(unittest.TestCase):
    def test_attachment_metadata_and_type_mismatch(self):
        message = EmailMessage()
        message["Subject"] = "Topic"
        message.set_content("Hello")
        payload = b"%PDF-1.4\nNeutral test fixture"
        message.add_attachment(
            payload, maintype="text", subtype="plain", filename="notes.txt"
        )
        parsed = read_eml(message.as_bytes())
        item = parsed["attachments"][0]
        self.assertEqual(item["detected_type"], "pdf")
        self.assertEqual(item["type_evidence"], "signature")
        self.assertEqual(item["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(item["size_bytes"], len(payload))
        self.assertEqual(item["extension"], ".txt")
        result = inspect_technical(parsed)
        self.assertTrue(
            {"attachment.extension_mismatch", "attachment.mime_mismatch"}
            <= {signal["id"] for signal in result["signals"]}
        )
        self.assertNotIn("Neutral test fixture", parsed["text"])

    def test_attachment_and_mime_limits_are_explicit(self):
        message = EmailMessage()
        message["Subject"] = "Topic"
        message.set_content("Hello")
        message.add_attachment(
            b"neutral fixture",
            maintype="application",
            subtype="octet-stream",
            filename="notes.txt",
        )
        with patch.dict(SETTINGS["attachments"], {"max_count": 0}):
            with self.assertRaises(InputError):
                read_eml(message.as_bytes())
        with patch.dict(SETTINGS["limits"], {"mime_parts": 2}):
            with self.assertRaises(InputError):
                read_eml(message.as_bytes())
        self.assertIsNone(
            inspect_technical(read_text("Topic", "Hello"))["attachments"]["count"]
        )

    def test_html_visible_domain_differs_without_network_requests(self):
        raw = b'Content-Type: text/html\nSubject: Topic\n\n<a href="https://files.example.org/info">https://example.com</a>'
        suffix_extractor.cache_clear()
        with (
            patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("network"),
            ),
            patch("urllib.request.urlopen", side_effect=AssertionError("network")),
        ):
            mail = read_eml(raw)
            result = inspect_technical(mail)
        self.assertEqual(mail["links"], ["https://files.example.org/info"])
        item = result["urls"]["items"][0]
        self.assertEqual(item["host"], "files.example.org")
        self.assertEqual(item["registered_domain"], "example.org")
        self.assertEqual(item["subdomain"], "files")
        self.assertEqual(item["visible_hosts"], ["example.com"])
        self.assertIn(
            "url.visible_target_mismatch", {item["id"] for item in result["signals"]}
        )

    def test_structural_url_indicators_do_not_expose_private_parameters(self):
        message = read_text(
            "Links",
            "http://192.0.2.1/info https://name:PRIVATE@example.invalid/?ref=https%3A%2F%2Fexample.test&token=PRIVATE https://żółć.invalid",
        )
        result = inspect_technical(message)
        self.assertNotIn("PRIVATE", str(result))
        self.assertTrue(
            {"url.ip_host", "url.userinfo", "url.nested_destination", "url.idn"}
            <= {item["id"] for item in result["signals"]}
        )
        self.assertEqual(result["urls"]["status"], "local_only")

    def test_invalid_relative_and_excessive_links(self):
        raw = b'Content-Type: text/html\nSubject: Topic\n\n<a href="http://">Bad</a><a href="/info">Local</a>'
        result = inspect_technical(read_eml(raw))
        self.assertEqual(
            {item["status"] for item in result["urls"]["items"]},
            {"invalid", "relative_or_unrecognized"},
        )
        self.assertEqual([item["id"] for item in result["signals"]], ["url.invalid"])
        with patch.dict(SETTINGS["urls"], {"max_links": 1}):
            with self.assertRaises(InputError):
                read_text("Topic", "https://example.invalid https://example.test")

    def test_authentication_headers_are_declared_not_verified(self):
        mail = read_eml(
            b"Subject: Topic\nAuthentication-Results: mx.example.invalid; spf=pass; dkim=pass; dmarc=pass\nDKIM-Signature: v=1; d=example.invalid; s=example; b=example\n\nHello"
        )
        report = inspect_technical(mail)
        auth = report["authentication"]
        self.assertEqual(auth["independent_verification"], "not_performed")
        self.assertTrue(auth["dkim_signature_present"])
        self.assertEqual(auth["methods"]["spf"]["status"], "declared")
        self.assertEqual(auth["methods"]["spf"]["results"], ["pass"])
        self.assertEqual(report["signals"], [])

    def test_authentication_conflicts_and_comments(self):
        raw = b'Authentication-Results: mx.example.invalid; spf=pass (comment; dmarc=fail); dkim=fail reason="note; spf=fail"\nReceived-SPF: softfail (declared result)\nSubject: Topic\n\nHello'
        result = inspect_technical(read_eml(raw))
        methods = result["authentication"]["methods"]
        self.assertEqual(methods["spf"]["status"], "ambiguous")
        self.assertEqual(methods["spf"]["results"], ["pass", "softfail"])
        self.assertEqual(methods["dmarc"]["status"], "missing")
        self.assertEqual(
            {item["id"] for item in result["signals"]},
            {"auth.spf_ambiguous", "auth.dkim_declared_problem"},
        )
        self.assertIsNone(
            inspect_technical(read_text("Topic", "Hello"))["authentication"][
                "dkim_signature_present"
            ]
        )

    def test_header_information_and_structured_signals(self):
        mail = read_eml(
            b"From: Team <office@example.invalid>\nReply-To: group@example.test\nSender: service@example.test\nReturn-Path: <bounce@example.test>\nMessage-ID: <123@example.test>\nReceived: from example.invalid by example.test\nReceived: from example.test by example.invalid\nSubject: Topic\n\nHello"
        )
        self.assertEqual(mail["header_counts"]["Received"], 2)
        self.assertEqual(mail["headers"]["Received"].count("\n"), 1)
        technical = inspect_technical(mail)
        self.assertEqual(technical["headers"]["received_count"], 2)
        self.assertEqual(technical["headers"]["trust"], "declared_headers_only")
        ids = {item["id"] for item in technical["signals"]}
        self.assertTrue(
            {
                "sender.reply_to_mismatch",
                "sender.sender_domain_mismatch",
                "sender.return_path_domain_mismatch",
                "header.message_id_domain_mismatch",
            }
            <= ids
        )
        self.assertTrue(
            all(item["source"] and item["limitations"] for item in technical["signals"])
        )

    def test_missing_and_unavailable_headers_are_not_attacks(self):
        pasted = inspect_technical(read_text("Topic", "Hello"))
        missing = inspect_technical(read_eml(b"Subject: Topic\n\nHello"))
        self.assertEqual(pasted["headers"]["status"], "unavailable")
        self.assertEqual(missing["headers"]["status"], "observed")
        self.assertIn("Authentication-Results", missing["headers"]["missing"])
        self.assertEqual(pasted["signals"], [])
        self.assertEqual(missing["signals"], [])

    def test_display_address_and_empty_return_path(self):
        mail = read_eml(
            b'From: "team@example.invalid" <office@example.test>\nReturn-Path: <>\nSubject: Topic\n\nHello'
        )
        signals = inspect_technical(mail)["signals"]
        self.assertEqual(
            [item["id"] for item in signals], ["sender.display_address_mismatch"]
        )
