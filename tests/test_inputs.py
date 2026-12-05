import unittest
from unittest.mock import patch

from ai_email_security.analyzer import analyze_text
from ai_email_security.batch import analyze_batch, process_batch
from ai_email_security.comparison import compare_text
from ai_email_security.eml_reader import InputError, MAX_BYTES, MAX_TEXT, read_text
from ai_email_security.config import SETTINGS
from ai_email_security.ollama_client import EngineUnavailable
from ai_email_security.language import detect_language
from ai_email_security.rules import find_signals
from tests.test_demo import VALID


class InputTests(unittest.TestCase):
    def test_language_detection_does_not_force_pl_or_en(self):
        english = (
            "This is an ordinary email about tomorrow morning and the meeting schedule."
        )
        polish = "Dzień dobry, chciałbym potwierdzić spotkanie jutro rano i omówić plan dnia."
        french = "Bonjour, merci de me confirmer la réunion prévue demain matin."
        for text, code in (
            (english, "en"),
            (polish, "pl"),
            (french, "other"),
            ("Hello", "unknown"),
            (f"{english}\n{polish}", "mixed"),
        ):
            with self.subTest(code=code):
                self.assertEqual(detect_language("", text)["code"], code)
        self.assertIn("chciałbym", read_text("", polish)["text"])

    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "old", "training_languages": ["en"]}),
    )
    def test_language_scope_is_explicit_for_english_only_artifacts(self, model):
        report = analyze_text(
            "Spotkanie",
            "Dzień dobry, chciałbym potwierdzić spotkanie jutro rano i omówić plan dnia.",
            engine="keras",
        )
        self.assertEqual(report["language"]["code"], "pl")
        self.assertEqual(report["language_scope"], "limited")
        self.assertIn("ograniczony", report["limitations"])
        compared = compare_text(
            "Spotkanie",
            "Dzień dobry, chciałbym potwierdzić spotkanie jutro rano i omówić plan dnia.",
            engines=["keras"],
            input_profile="subject_body",
        )
        self.assertEqual(
            compared["results"]["keras"]["report"]["language_scope"], "limited"
        )

    def test_batch_is_bounded_and_isolates_failures(self):
        files = [
            b"Subject: A\n\nHello",
            b"",
            b"Subject: C\n\nHello",
            b"Subject: D\n\nHello",
        ]
        responses = [
            {"analysis": VALID},
            EngineUnavailable("private"),
            {"analysis": VALID},
        ]
        with patch("ai_email_security.batch.analyze", side_effect=responses) as model:
            report = analyze_batch(files, analyze_one=model)
        self.assertEqual(
            [item["status"] for item in report["results"]],
            ["completed", "rejected", "unavailable", "completed"],
        )
        self.assertEqual(
            [call.args[0] for call in model.call_args_list],
            [files[0], files[2], files[3]],
        )
        self.assertNotIn("private", str(report))
        self.assertEqual(report["statuses"]["completed"], 2)

    def test_batch_preflight_does_not_run_models_on_excessive_requests(self):
        model = unittest.mock.Mock(return_value={"analysis": VALID})
        with patch.dict(SETTINGS["limits"], {"batch_files": 2, "batch_bytes": 6}):
            for files in ([], [b"x"] * 3, [b"1234", b"5678"], b"not a batch"):
                with self.assertRaises(InputError):
                    analyze_batch(files, analyze_one=model)
        model.assert_not_called()
        with patch.dict(SETTINGS["limits"], {"batch_bytes": MAX_BYTES * 2}):
            report = analyze_batch([b"x" * (MAX_BYTES + 1), b"ok"], analyze_one=model)
        self.assertEqual(report["results"][0]["status"], "rejected")
        model.assert_called_once_with(b"ok")

    def test_batch_runner_tracks_original_index_and_status(self):
        from unittest.mock import Mock

        cases = Mock(side_effect=[{"status": "incomplete"}, {"analysis": VALID}])
        events = []
        report = process_batch(
            [b"a", b"", b"c"], run_case=cases, progress=events.append
        )
        self.assertEqual(
            [call.args for call in cases.call_args_list], [(0, b"a"), (2, b"c")]
        )
        self.assertEqual(
            report["statuses"], {"incomplete": 1, "rejected": 1, "completed": 1}
        )
        self.assertEqual(report["status"], "limited")
        self.assertEqual(
            [
                (event["case"], event["status"])
                for event in events
                if event["stage"] == "batch_case" and event["status"] != "running"
            ],
            [(0, "error"), (1, "error"), (2, "success")],
        )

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
