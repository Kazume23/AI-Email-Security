import json
import unittest
from unittest.mock import patch

from ai_email_security.eml_reader import InputError, read_eml
from ai_email_security.ollama_client import EngineUnavailable
from ai_email_security.pipeline import prepare_eml, prepare_text
from ai_email_security.rules import inspect_technical
from tests.test_demo import VALID


class PipelinePreparationTests(unittest.TestCase):
    def test_prepared_session_uses_one_parse_and_one_technical_pass(self):
        order = []

        def result(engine):
            def run(*args, **kwargs):
                order.append(engine)
                return (VALID, {"model": engine}) if engine != "qwen" else VALID

            return run

        with (
            patch("ai_email_security.pipeline.read_eml", wraps=read_eml) as parser,
            patch(
                "ai_email_security.pipeline.inspect_technical", wraps=inspect_technical
            ) as technical,
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                side_effect=result("keras"),
            ) as keras,
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                side_effect=result("xgboost"),
            ),
            patch(
                "ai_email_security.analyzer.analyze_with_model",
                side_effect=result("qwen"),
            ),
        ):
            session = prepare_eml(b"Subject: Meeting\n\nWe will meet in the afternoon.")
            independent = session.independent_results(bundles={"keras": "fixed"})
            self.assertIs(
                session.independent("keras", bundle_id="fixed"), independent["keras"]
            )
            self.assertEqual(order, ["keras", "xgboost", "qwen"])
            self.assertEqual(keras.call_args.args[1], "fixed")
            session.independent("qwen", input_profile="subject_body")
            self.assertEqual(order, ["keras", "xgboost", "qwen", "qwen"])
        parser.assert_called_once()
        technical.assert_called_once()
        self.assertTrue(
            all(result["status"] == "success" for result in independent.values())
        )
        json.dumps(independent, allow_nan=False)

    def test_progress_corresponds_to_actual_work_and_failure(self):
        events = []
        with (
            patch(
                "ai_email_security.keras_client.load_bundle",
                side_effect=EngineUnavailable(code="keras_model_unavailable"),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID),
        ):
            session = prepare_text(
                "Meeting", "Private meeting is on Friday.", progress=events.append
            )
            results = session.independent_results(engines=("keras", "qwen"))
        sequence = [(event["stage"], event["status"]) for event in events]
        self.assertEqual(
            sequence[:4],
            [
                ("read_email", "running"),
                ("language", "running"),
                ("language", "success"),
                ("read_email", "success"),
            ],
        )
        for stage in ("headers", "authentication", "urls", "attachments"):
            self.assertIn((stage, "running"), sequence)
            self.assertIn((stage, "success"), sequence)
        self.assertNotIn(("reputation", "running"), sequence)
        self.assertIn(("keras_load", "unavailable"), sequence)
        self.assertNotIn(("keras_classify", "running"), sequence)
        self.assertEqual(sequence[-2:], [("qwen", "running"), ("qwen", "success")])
        self.assertEqual(results["keras"]["status"], "unavailable")
        self.assertEqual(results["qwen"]["status"], "success")
        self.assertNotIn("Private meeting", json.dumps(events))

    @patch("ai_email_security.pipeline.run_engine")
    def test_bad_input_reports_read_failure_without_running_models(self, engine):
        events = []
        with self.assertRaises(InputError):
            prepare_eml(b"", progress=events.append)
        engine.assert_not_called()
        self.assertEqual(events[-1]["stage"], "read_email")
        self.assertEqual(events[-1]["status"], "error")
