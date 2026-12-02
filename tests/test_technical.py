import unittest

from ai_email_security.eml_reader import read_eml, read_text
from ai_email_security.rules import inspect_technical


class TechnicalTests(unittest.TestCase):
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
