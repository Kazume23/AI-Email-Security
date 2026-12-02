import json
import unittest
from unittest.mock import patch

from ai_email_security.comparison import compare, compare_prepared
from ai_email_security.eml_reader import read_eml, InputError
from ai_email_security.ollama_client import EngineUnavailable, AnalysisError
from tests.test_demo import VALID


class ComparisonTests(unittest.TestCase):
    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        side_effect=EngineUnavailable("private"),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "fake"}),
    )
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_explicit_third_engine_and_bundle_selection(self, qwen, keras, xgboost):
        raw = b"Subject: demo\n\nHello"
        report = compare(raw)
        self.assertEqual(list(report["results"]), ["keras", "qwen"])
        xgboost.assert_not_called()
        with patch("ai_email_security.comparison.read_eml", wraps=read_eml) as parser:
            report = compare(
                raw,
                engines=["keras", "xgboost", "qwen"],
                bundles={"keras": "fixed-keras", "xgboost": "fixed-xgb"},
            )
        parser.assert_called_once()
        self.assertEqual(list(report["results"]), ["keras", "xgboost", "qwen"])
        self.assertEqual(report["results"]["xgboost"]["status"], "unavailable")
        self.assertIsNone(report["results"]["xgboost"]["verdict"])
        self.assertIsNone(report["agreement"])
        self.assertEqual(keras.call_args.args[1], "fixed-keras")
        self.assertEqual(xgboost.call_args.args[1], "fixed-xgb")
        self.assertEqual(report["results"]["qwen"]["status"], "success")

    @patch("ai_email_security.comparison.read_eml")
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_prepared_comparison_can_run_selected_engine(self, qwen, parser):
        mail = {"headers": {"Subject": "Topic"}, "text": "Hello"}
        report = compare_prepared(mail, [], engines=["qwen"], parsing_seconds=0.5)
        parser.assert_not_called()
        qwen.assert_called_once()
        self.assertEqual(list(report["results"]), ["qwen"])
        self.assertIsNone(report["agreement"])
        self.assertGreaterEqual(report["total_seconds"], 0.5)
        for engines in ([], ["qwen", "qwen"], ["unknown"]):
            with self.assertRaises(ValueError):
                compare_prepared(mail, [], engines=engines)

    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "fake"}),
    )
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_controlled_profile_only_passes_subject_and_body(self, qwen, keras):
        raw = b"Subject: demo\nFrom: a@example.invalid\nReply-To: b@example.invalid\n\nHello"
        report = compare(raw, input_profile="subject_body")
        self.assertEqual(report["comparison_scope"], "shared_subject_body")
        self.assertEqual(qwen.call_args.args[0], keras.call_args.args[0])
        self.assertEqual(qwen.call_args.args[1], [])
        self.assertEqual(set(qwen.call_args.args[0]), {"headers", "text"})
        self.assertTrue(report["rule_signals"])

    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(
            VALID,
            {"model": "fake", "score": 0.5, "thresholds": {"low": 0.2, "high": 0.8}},
        ),
    )
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_one_parse_and_legacy_reports(self, qwen, keras):
        with patch("ai_email_security.comparison.read_eml", wraps=read_eml) as parser:
            report = compare(b"Subject: demo\n\nHello")
        parser.assert_called_once()
        self.assertTrue(report["agreement"])
        self.assertIsNone(report["results"]["qwen"]["score"])
        self.assertEqual(report["results"]["keras"]["report"]["analysis"], VALID)
        json.dumps(report, allow_nan=False)

    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "fake"}),
    )
    def test_independent_failures(self, keras):
        for exc, status in [
            (EngineUnavailable("private"), "unavailable"),
            (AnalysisError("private"), "error"),
            (RuntimeError("private"), "error"),
        ]:
            with patch(
                "ai_email_security.analyzer.analyze_with_model", side_effect=exc
            ):
                report = compare(b"Subject: demo\n\nHello")
            self.assertEqual(report["results"]["keras"]["status"], "success")
            self.assertEqual(report["results"]["qwen"]["status"], status)
            self.assertIsNone(report["agreement"])
            self.assertNotIn("private", json.dumps(report))

    @patch("ai_email_security.analyzer.analyze_with_model")
    def test_invalid_input_runs_no_engine(self, model):
        with self.assertRaises(InputError):
            compare(b"")
        model.assert_not_called()
