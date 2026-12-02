import json
import unittest
from unittest.mock import patch

from ai_email_security.eml_reader import InputError, read_eml
from ai_email_security.ollama_client import EngineUnavailable
from ai_email_security.pipeline import analyze_pipeline, prepare_eml, prepare_text
from ai_email_security.qwen_prompts import FINAL, INDEPENDENT, compact_result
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


class FinalDecisionTests(unittest.TestCase):
    @patch("ai_email_security.pipeline.call_model")
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        return_value=(
            VALID,
            {"model": "xgb", "score": 0.6, "thresholds": {"low": 0.3, "high": 0.8}},
        ),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(
            VALID,
            {
                "model": "historical",
                "score": 0.7,
                "thresholds": {"low": 0.4, "high": 0.9},
                "training_languages": ["en"],
                "research_profile": "historical",
            },
        ),
    )
    def test_final_is_separate_validated_model_stage(
        self, keras, xgboost, independent, final
    ):
        response = {**VALID, "verdict": "safe", "risk": "low", "categories": []}

        def finish(data, *, system, role, diagnostics):
            self.assertEqual(system, FINAL)
            self.assertNotEqual(system, INDEPENDENT)
            self.assertEqual(role, "final")
            diagnostics["response_model"] = "qwen3:4b"
            return response

        final.side_effect = finish
        raw = b"Subject: Meeting\nFrom: a@example.invalid\n\nWe will meet in the afternoon."
        report = analyze_pipeline(raw)
        independent.assert_called_once()
        keras.assert_called_once()
        xgboost.assert_called_once()
        final.assert_called_once()
        data = final.call_args.args[0]
        self.assertEqual(data["email"]["headers"]["From"], "a@example.invalid")
        self.assertIn("technical", data)
        self.assertEqual(
            data["previous_results"]["keras"]["research_profile"], "historical"
        )
        self.assertEqual(data["previous_results"]["xgboost"]["score"], 0.6)
        self.assertNotIn("score", data["previous_results"]["qwen"])
        self.assertNotIn("diagnostics", json.dumps(data["previous_results"]))
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["final"]["verdict"], "safe")
        self.assertEqual(report["final"]["role"], "final")
        self.assertEqual(report["final"]["model"], "qwen3:4b")
        self.assertIsNone(report["final"]["score"])
        self.assertEqual(report["results"]["qwen"]["verdict"], "suspicious")
        json.dumps(report, allow_nan=False)

    @patch("ai_email_security.pipeline.call_model", return_value=VALID)
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "keras"}),
    )
    @patch("ai_email_security.xgboost_client.analyze_with_xgboost")
    def test_text_only_ablation_has_no_technical_or_excluded_model_results(
        self, xgboost, keras, independent, final
    ):
        session = prepare_eml(b"Subject: Meeting\nFrom: a@example.invalid\n\nHello")
        report = session.layered(engines=["keras", "qwen"], include_technical=False)
        data = final.call_args.args[0]
        self.assertEqual(set(data["email"]), {"headers", "text"})
        self.assertEqual(set(data["email"]["headers"]), {"Subject"})
        self.assertNotIn("technical", data)
        self.assertEqual(data["excluded_stages"], ["xgboost"])
        self.assertEqual(set(data["previous_results"]), {"keras", "qwen"})
        xgboost.assert_not_called()
        self.assertEqual(report["status"], "completed")
        self.assertIsNone(report["technical"])
        self.assertEqual(report["final"]["input_profile"], "layered_subject_body")

    def test_compact_intermediate_observations_are_explicitly_bounded(self):
        item = {
            "status": "success",
            "engine": "qwen",
            "evidence": ["x" * 1500] * 8,
            "explanation": "x" * 2000,
            "analysis_limitations": ["x" * 500] * 5,
            "report": {"diagnostics": {"private": "do not copy"}},
        }
        compact = compact_result(item)
        self.assertTrue(compact["evidence"]["abridged"])
        self.assertTrue(compact["explanation_abridged"])
        self.assertTrue(compact["limitations"]["abridged"])
        self.assertNotIn("do not copy", json.dumps(compact))
