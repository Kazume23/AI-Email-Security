import unittest
from unittest.mock import patch

from ai_email_security.analyzer import analyze_text
from ai_email_security.comparison import compare_text
from ai_email_security.eml_reader import InputError, MAX_TEXT, read_text
from ai_email_security.rules import find_signals
from tests.test_demo import VALID


class InputTests(unittest.TestCase):
    def test_pasted_text_uses_shared_structure(self):
        mail = read_text(
            "Spotkanie", "Dzień dobry, zażółć gęślą jaźń. https://example.invalid/info"
        )
        self.assertEqual(mail["input_kind"], "pasted")
        self.assertEqual(mail["headers"]["Subject"], "Spotkanie")
        self.assertEqual(mail["headers"]["From"], "")
        self.assertEqual(mail["links"], ["https://example.invalid/info"])
        self.assertEqual(mail["attachments"], [])
        self.assertEqual(find_signals(mail), [])
        self.assertIn("zażółć", mail["text"])

    def test_pasted_limits(self):
        for subject, body in (("", "  "), (None, "Hi"), ("", "a" * (MAX_TEXT + 1))):
            with self.assertRaises(InputError):
                read_text(subject, body)

    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_text_analysis_reuses_existing_model(self, model):
        report = analyze_text("Topic", "Hello")
        self.assertEqual(report["analysis"], VALID)
        self.assertIn("niedostępne", report["limitations"])
        self.assertEqual(model.call_args.args[0], read_text("Topic", "Hello"))
        self.assertEqual(model.call_args.args[1], [])
        result = compare_text("Topic", "Hello", engines=["qwen"])
        self.assertEqual(result["results"]["qwen"]["status"], "success")
        self.assertEqual(result["results"]["qwen"]["report"]["analysis"], VALID)
