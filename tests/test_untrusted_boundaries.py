import base64
import hashlib
import json
import os
import unittest
from email.message import EmailMessage
from unittest.mock import patch

from ai_email_security.analyzer import analyze
from ai_email_security.ollama_client import AnalysisError, MODEL
from ai_email_security.pipeline import analyze_pipeline, analyze_pipeline_text
from ai_email_security.qwen_prompts import ROLE_PROMPTS
from ai_email_security.reputation import KEY_ENV, reputation_client
from tests.test_demo import VALID


def envelope(result, **fields):
    return {
        "done": True,
        "done_reason": "stop",
        "model": MODEL,
        "message": {"content": json.dumps(result)},
        **fields,
    }


class UntrustedBoundaryTests(unittest.TestCase):
    def test_literal_html_attachment_header_and_intermediate_text_stay_in_data(self):
        requests = []
        markers = (
            "HEADER_TEST_MARKER",
            "BODY_TEST_MARKER",
            "HTML_TEST_MARKER",
            "ATTACHMENT_TEST_MARKER",
        )
        previous = "MODEL_OUTPUT_TEST_MARKER"
        hidden = "HIDDEN_HTML_TEST_MARKER"
        email = EmailMessage()
        email["Subject"] = markers[0]
        email.set_content("The ordinary note includes " + markers[1])
        email.add_alternative(
            f"<p>{markers[2]}</p><script>{hidden}</script>", subtype="html"
        )
        email.add_attachment(
            markers[3].encode(), maintype="text", subtype="plain", filename="agenda.txt"
        )

        def transport(req, timeout):
            payload = json.loads(req.data)
            requests.append(payload)
            result = {**VALID, "evidence": [previous]} if len(requests) == 1 else VALID
            return envelope(result), 100

        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "fixture"}),
            ),
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                return_value=(VALID, {"model": "fixture"}),
            ),
            patch("ai_email_security.ollama_client.http_json", side_effect=transport),
        ):
            report = analyze_pipeline(email.as_bytes())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(requests), 2)
        for index, payload in enumerate(requests):
            system, user = payload["messages"]
            self.assertEqual(
                system["content"], ROLE_PROMPTS[("independent", "final")[index]]
            )
            self.assertEqual([system["role"], user["role"]], ["system", "user"])
            self.assertNotIn("tools", payload)
            for marker in (*markers, previous, hidden):
                self.assertNotIn(marker, system["content"])
            for marker in markers:
                self.assertIn(marker, user["content"])
            self.assertNotIn(hidden, user["content"])
            self.assertEqual(payload["think"], False)
        self.assertNotIn(previous, requests[0]["messages"][1]["content"])
        self.assertIn(previous, requests[1]["messages"][1]["content"])

    def test_external_service_messages_are_not_forwarded_as_model_instructions(self):
        reputation_client.cache_clear()
        self.addCleanup(reputation_client.cache_clear)
        digest = hashlib.sha256(b"example.com/").digest()
        response = {
            "cacheDuration": "60s",
            "message": "SERVICE_TEST_MARKER",
            "fullHashes": [
                {
                    "fullHash": base64.urlsafe_b64encode(digest).decode(),
                    "fullHashDetails": [
                        {
                            "threatType": "SOCIAL_ENGINEERING",
                            "message": "SERVICE_TEST_MARKER",
                        }
                    ],
                }
            ],
        }
        calls = []

        def transport(req, timeout):
            calls.append(json.loads(req.data))
            return envelope(VALID), 100

        with (
            patch.dict(os.environ, {KEY_ENV: "local-test-key"}),
            patch("ai_email_security.reputation.request_hashes", return_value=response),
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "fixture"}),
            ),
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                return_value=(VALID, {"model": "fixture"}),
            ),
            patch("ai_email_security.ollama_client.http_json", side_effect=transport),
        ):
            report = analyze_pipeline_text(
                "Meeting",
                "Reference https://example.com/ for the meeting.",
                reputation=True,
            )
        self.assertEqual(len(calls), 2)
        for payload in calls:
            self.assertNotIn("SERVICE_TEST_MARKER", json.dumps(payload))
            self.assertNotIn("local-test-key", json.dumps(payload))
            data = json.loads(payload["messages"][1]["content"])
            self.assertEqual(
                data["technical"]["reputation"]["items"][0]["threat_types"],
                ["SOCIAL_ENGINEERING"],
            )
        self.assertEqual(report["technical"]["reputation"]["status"], "checked")

    def test_unexpected_model_identity_and_tool_calls_are_rejected(self):
        for response, code in (
            (envelope(VALID, model="unexpected-model"), "model_mismatch"),
            (envelope(VALID, model={"name": MODEL}), "invalid_envelope"),
            (
                envelope(
                    VALID,
                    message={
                        "content": json.dumps(VALID),
                        "tool_calls": [{"name": "unavailable"}],
                    },
                ),
                "invalid_envelope",
            ),
        ):
            with (
                self.subTest(code=code),
                patch(
                    "ai_email_security.ollama_client.http_json",
                    return_value=(response, 100),
                ),
            ):
                with self.assertRaises(AnalysisError) as caught:
                    analyze(b"Subject: Meeting\n\nOrdinary note.")
                self.assertEqual(caught.exception.code, code)
