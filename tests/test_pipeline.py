import json
import unittest
from email.message import EmailMessage
from unittest.mock import Mock, patch

from ai_email_security.batch import analyze_batch
from ai_email_security.eml_reader import InputError, read_eml
from ai_email_security.ollama_client import AnalysisError, EngineUnavailable
from ai_email_security.pipeline import (
    analyze_multiagent,
    analyze_pipeline,
    analyze_pipeline_text,
    prepare_eml,
    prepare_text,
)
from ai_email_security.qwen_prompts import (
    FINAL,
    INDEPENDENT,
    ROLE_PROMPTS,
    compact_result,
)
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
            self.assertIs(
                session.independent(
                    "keras", bundle_id="fixed", input_profile="subject_body"
                ),
                independent["keras"],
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

    @patch("ai_email_security.pipeline.call_model", return_value=VALID)
    @patch(
        "ai_email_security.analyzer.analyze_with_model",
        side_effect=AnalysisError("private message", code="timeout"),
    )
    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        return_value=(VALID, {"model": "xgb"}),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        side_effect=EngineUnavailable("private path", code="keras_model_unavailable"),
    )
    def test_partial_failures_do_not_prevent_valid_final(
        self, keras, xgboost, independent, final
    ):
        events = []
        report = analyze_pipeline_text(
            "Meeting", "Our meeting is Friday.", progress=events.append
        )
        self.assertEqual(report["status"], "limited")
        self.assertEqual(report["missing_stages"], ["keras", "qwen"])
        self.assertEqual(report["results"]["xgboost"]["status"], "success")
        self.assertEqual(report["final"]["status"], "success")
        self.assertEqual(report["final"]["verdict"], VALID["verdict"])
        previous = final.call_args.args[0]["previous_results"]
        self.assertIsNone(previous["keras"]["verdict"])
        self.assertEqual(previous["keras"]["status"], "unavailable")
        self.assertEqual(previous["qwen"]["error_code"], "timeout")
        self.assertIsNone(previous["qwen"]["risk"])
        self.assertNotIn("private message", json.dumps(report))
        self.assertNotIn("private path", json.dumps(report))
        self.assertIn(
            ("qwen_final", "success"), [(e["stage"], e["status"]) for e in events]
        )

    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        return_value=(VALID, {"model": "xgb"}),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "keras"}),
    )
    def test_final_http_failure_and_invalid_json_keep_independent_results(
        self, keras, xgboost
    ):
        valid = {
            "done": True,
            "done_reason": "stop",
            "model": "qwen3:4b",
            "message": {"content": json.dumps(VALID)},
        }
        invalid = {**valid, "message": {"content": "not-json"}}
        for failure, code in (
            (AnalysisError("private", code="timeout"), "timeout"),
            ((invalid, 100), "invalid_json"),
        ):
            with (
                self.subTest(code=code),
                patch(
                    "ai_email_security.ollama_client.http_json",
                    side_effect=[(valid, 100), failure],
                ) as transport,
            ):
                report = analyze_pipeline(b"Subject: Meeting\n\nWe meet tomorrow.")
            self.assertEqual(transport.call_count, 2)
            self.assertEqual(report["status"], "incomplete")
            self.assertTrue(
                all(item["status"] == "success" for item in report["results"].values())
            )
            self.assertIsNone(report["final"]["verdict"])
            self.assertIsNone(report["final"]["risk"])
            self.assertEqual(report["final"]["error"]["code"], code)
            self.assertEqual(report["stage_issues"][-1]["stage"], "final")
            self.assertIsNotNone(report["technical"])
            self.assertNotIn("private", json.dumps(report))

    @patch("ai_email_security.pipeline.final_data", side_effect=ValueError("private"))
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        return_value=(VALID, {"model": "xgb"}),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "keras"}),
    )
    def test_final_preparation_failure_is_contained(
        self, keras, xgboost, independent, data
    ):
        report = analyze_pipeline_text("Meeting", "We meet tomorrow.")
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["final"]["verdict"])
        self.assertEqual(report["results"]["qwen"]["status"], "success")

    @patch("ai_email_security.ollama_client.http_json")
    @patch(
        "ai_email_security.xgboost_client.analyze_with_xgboost",
        return_value=(VALID, {"model": "xgb"}),
    )
    @patch(
        "ai_email_security.keras_client.analyze_with_keras",
        return_value=(VALID, {"model": "keras"}),
    )
    def test_input_budget_failure_keeps_classifiers_without_sending_clipped_data(
        self, keras, xgboost, http
    ):
        report = analyze_pipeline_text("Meeting", "ą" * 8000)
        http.assert_not_called()
        self.assertEqual(report["results"]["qwen"]["error"]["code"], "input_limit")
        self.assertEqual(report["final"]["error"]["code"], "input_limit")
        self.assertEqual(report["results"]["keras"]["status"], "success")
        self.assertIsNone(report["final"]["verdict"])

    @patch("ai_email_security.pipeline.call_model", return_value=VALID)
    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    @patch(
        "ai_email_security.rules.check_reputation",
        return_value=({"status": "unavailable", "error_code": "missing_key"}, []),
    )
    def test_optional_reputation_problem_is_visible(
        self, reputation, independent, final
    ):
        events = []
        session = prepare_text(
            "Meeting", "We meet Friday.", reputation=True, progress=events.append
        )
        report = session.layered(engines=["qwen"])
        self.assertEqual(report["status"], "limited")
        self.assertEqual(report["missing_stages"], ["reputation"])
        self.assertIn(
            ("reputation", "unavailable"),
            [(event["stage"], event["status"]) for event in events],
        )
        self.assertEqual(report["stage_issues"][0]["error_code"], "missing_key")

    def test_batch_keeps_limited_and_incomplete_reports(self):
        reports = [
            {"status": "limited", "final": {"verdict": "suspicious"}},
            {"status": "incomplete", "final": {"verdict": None}},
        ]
        batch = analyze_batch([b"a", b"b"], analyze_one=Mock(side_effect=reports))
        self.assertEqual(batch["statuses"], {"limited": 1, "incomplete": 1})
        self.assertEqual([item["report"] for item in batch["results"]], reports)


class MultiagentTests(unittest.TestCase):
    @patch("ai_email_security.pipeline.call_model")
    @patch("ai_email_security.analyzer.analyze_with_model")
    @patch("ai_email_security.keras_client.analyze_with_keras")
    @patch("ai_email_security.xgboost_client.analyze_with_xgboost")
    def test_exactly_three_distinct_roles_with_separated_inputs(
        self, xgboost, keras, independent, model
    ):
        requests = []

        def finish(data, *, system, role, diagnostics):
            requests.append((role, system, data))
            diagnostics["response_model"] = "qwen3:4b"
            return VALID

        model.side_effect = finish
        raw = b"Subject: Meeting\nFrom: a@example.invalid\nReply-To: b@example.invalid\n\nOur ordinary meeting is on Friday."
        events = []
        with patch("ai_email_security.pipeline.read_eml", wraps=read_eml) as parser:
            report = analyze_multiagent(raw, progress=events.append)
        parser.assert_called_once()
        self.assertEqual(
            [item[0] for item in requests], ["social", "technical", "verifier"]
        )
        self.assertEqual(len({item[1] for item in requests}), 3)
        for role, system, _ in requests:
            self.assertEqual(system, ROLE_PROMPTS[role])
        social, technical, verifier = (item[2] for item in requests)
        self.assertIn("ordinary meeting", social["email"]["text"])
        self.assertNotIn("technical", social)
        self.assertNotIn("text", technical["email"])
        self.assertIn("technical", technical)
        self.assertIn("ordinary meeting", verifier["email"]["text"])
        self.assertEqual(list(verifier["previous_results"]), ["social", "technical"])
        self.assertEqual(verifier["previous_results"]["social"]["role"], "social")
        self.assertEqual(report["schema_version"], "multiagent-v1")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["final"]["role"], "verifier")
        self.assertEqual(report["final"]["input_profile"], "agent_verifier")
        self.assertIsNone(report["final"]["score"])
        self.assertEqual(report["results"]["social"]["report"]["rule_signals"], [])
        self.assertEqual(
            [
                event["stage"]
                for event in events
                if event["stage"].startswith("qwen_") and event["status"] == "running"
            ],
            ["qwen_social", "qwen_technical", "qwen_verifier"],
        )
        keras.assert_not_called()
        xgboost.assert_not_called()
        independent.assert_not_called()

    def test_role_transport_and_validation_boundaries(self):
        requests = []
        marker = "UNTRUSTED_TEST_MARKER"
        previous_marker = "ROLE_OUTPUT_TEST_MARKER"
        response = {
            **VALID,
            "evidence": [previous_marker],
            "explanation": "Neutral observation.",
        }

        def transport(request, timeout):
            payload = json.loads(request.data)
            requests.append(payload)
            self.assertEqual(
                [msg["role"] for msg in payload["messages"]], ["system", "user"]
            )
            self.assertNotIn("tools", payload)
            self.assertFalse(payload["think"])
            self.assertFalse(payload["stream"])
            self.assertNotIn(marker, payload["messages"][0]["content"])
            self.assertNotIn(previous_marker, payload["messages"][0]["content"])
            content = response if len(requests) == 1 else VALID
            envelope = {
                "done": True,
                "done_reason": "stop",
                "model": "qwen3:4b",
                "message": {"content": json.dumps(content)},
            }
            return envelope, 100

        email = EmailMessage()
        email["Subject"] = "Meeting"
        email.set_content("The meeting is tomorrow.")
        email.add_attachment(
            marker.encode(), maintype="text", subtype="plain", filename="agenda.txt"
        )
        with patch("ai_email_security.ollama_client.http_json", side_effect=transport):
            result = analyze_multiagent(email.as_bytes())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(requests), 3)
        social, technical, verifier = (
            json.loads(item["messages"][1]["content"]) for item in requests
        )
        self.assertEqual(social["email"]["attachments"][0]["extracted_text"], marker)
        self.assertNotIn("extracted_text", technical["email"]["attachments"][0])
        self.assertEqual(verifier["email"]["attachments"][0]["extracted_text"], marker)
        self.assertIn(
            previous_marker, verifier["previous_results"]["social"]["evidence"]["items"]
        )
        hashes = [
            result["results"][role]["report"]["diagnostics"]["system_sha256"]
            for role in ("social", "technical")
        ]
        hashes.append(result["final"]["report"]["diagnostics"]["system_sha256"])
        self.assertEqual(len(set(hashes)), 3)

    def test_agent_failure_is_not_replaced_by_a_verdict(self):
        valid = {
            "done": True,
            "done_reason": "stop",
            "model": "qwen3:4b",
            "message": {"content": json.dumps(VALID)},
        }
        malformed = {**valid, "message": {"content": json.dumps({"verdict": "safe"})}}
        unfinished = {**valid, "done_reason": "length"}
        cases = (
            ([(valid, 100), (malformed, 100), (valid, 100)], "limited", "success"),
            (
                [
                    (valid, 100),
                    EngineUnavailable("private", code="ollama_unavailable"),
                    (unfinished, 100),
                ],
                "incomplete",
                "error",
            ),
        )
        for responses, status, final_status in cases:
            with (
                self.subTest(status=status),
                patch(
                    "ai_email_security.ollama_client.http_json", side_effect=responses
                ) as http,
            ):
                report = analyze_multiagent(b"Subject: Meeting\n\nWe meet tomorrow.")
            self.assertEqual(http.call_count, 3)
            self.assertEqual(report["status"], status)
            self.assertEqual(report["results"]["social"]["status"], "success")
            self.assertIsNone(report["results"]["technical"]["verdict"])
            self.assertEqual(report["final"]["status"], final_status)
            self.assertEqual(
                report["final"]["verdict"],
                VALID["verdict"] if final_status == "success" else None,
            )
            final_request = json.loads(http.call_args.args[0].data)
            data = json.loads(final_request["messages"][1]["content"])
            self.assertIsNone(data["previous_results"]["technical"]["verdict"])
            self.assertNotIn("private", json.dumps(report))
