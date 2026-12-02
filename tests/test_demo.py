import json
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError, HTTPError
from ai_email_security.eml_reader import read_eml, InputError, MAX_BYTES
from ai_email_security.rules import find_signals
from ai_email_security.ollama_client import (
    validate,
    analyze_with_model,
    AnalysisError,
    EngineUnavailable,
    ollama_snapshot,
)
from ai_email_security.analyzer import analyze

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
VALID = {
    "verdict": "suspicious",
    "risk": "medium",
    "evidence": ["Żądanie danych."],
    "explanation": "Próba wyłudzenia.",
    "recommendation": "Zweryfikuj nadawcę.",
    "categories": ["credential_theft"],
    "limitations": ["Brak niezależnej weryfikacji."],
}


class ReaderTests(unittest.TestCase):
    def test_samples(self):
        for path in SAMPLES.glob("*.eml"):
            self.assertTrue(read_eml(path.read_bytes())["text"])

    def test_html_and_rules(self):
        mail = read_eml((SAMPLES / "credentials.eml").read_bytes())
        self.assertIn("https://login.example.net/verify", mail["links"])
        self.assertNotIn("<p>", mail["text"])
        self.assertTrue(find_signals(mail))

    def test_attachment(self):
        mail = read_eml((SAMPLES / "attachment.eml").read_bytes())
        self.assertEqual(mail["attachments"][0]["name"], "invoice.exe")
        self.assertGreater(mail["attachments"][0]["size_bytes"], 0)
        self.assertTrue(find_signals(mail))
        self.assertNotIn("Harmless", mail["text"])

    def test_missing_headers(self):
        self.assertEqual(read_eml(b"Subject: test\n\nHello")["headers"]["From"], "")

    def test_invalid_inputs(self):
        for raw in (
            b"",
            b"not an email",
            b"x" * (MAX_BYTES + 1),
            b"Subject: x\n\n" + b"a" * 17000,
            b"MIME-Version: 1.0\nContent-Type: multipart/mixed; boundary=x\n\nbroken",
        ):
            with self.assertRaises(InputError):
                read_eml(raw)

    def test_html_script_hidden(self):
        mail = read_eml(
            b"Content-Type: text/html\n\n<script>bad()</script><p>Hello</p>"
        )
        self.assertNotIn("bad()", mail["text"])


class ModelTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate(VALID.copy()), VALID)
        legacy = {
            key: value
            for key, value in VALID.items()
            if key not in ("categories", "limitations")
        }
        self.assertEqual(validate(legacy), legacy)
        with self.assertRaises(AnalysisError):
            validate(legacy, require_extended=True)
        for changes in (
            {"risk": "high"},
            {"verdict": []},
            {"evidence": "text"},
            {"explanation": ""},
            {"extra": 1},
            {"categories": ["unknown_category"]},
            {"categories": ["phishing", "phishing"]},
            {"limitations": [12]},
        ):
            with self.assertRaises(AnalysisError):
                validate(dict(VALID, **changes))

    @patch("ai_email_security.ollama_client.request.build_opener")
    def test_transport_errors(self, build):
        for failure, code, kind in (
            (URLError("offline"), "transport_error", AnalysisError),
            (
                URLError(ConnectionRefusedError()),
                "ollama_unavailable",
                EngineUnavailable,
            ),
            (TimeoutError(), "timeout", AnalysisError),
            (URLError(TimeoutError()), "timeout", AnalysisError),
            (
                HTTPError("local", 404, "missing", {}, None),
                "model_missing",
                EngineUnavailable,
            ),
        ):
            build.return_value.open.side_effect = failure
            with self.assertRaises(kind) as caught:
                analyze_with_model({}, [])
            self.assertEqual(caught.exception.code, code)
            self.assertIsNone(caught.exception.diagnostics["server_total_seconds"])
            self.assertGreaterEqual(caught.exception.diagnostics["elapsed_seconds"], 0)

    @patch("ai_email_security.ollama_client.request.build_opener")
    def test_ollama_durations_and_response_failures(self, build):
        response = build.return_value.open.return_value.__enter__.return_value
        envelope = {
            "done": True,
            "done_reason": "stop",
            "model": "qwen3:4b",
            "total_duration": 2000000000,
            "load_duration": 1000000000,
            "prompt_eval_count": 30,
            "prompt_eval_duration": 200000000,
            "eval_count": 12,
            "eval_duration": 500000000,
            "message": {"content": json.dumps(VALID)},
        }
        response.read.return_value = json.dumps(envelope).encode()
        diagnostics = {}
        self.assertEqual(analyze_with_model({}, [], diagnostics=diagnostics), VALID)
        self.assertEqual(diagnostics["server_total_seconds"], 2)
        self.assertEqual(diagnostics["load_seconds"], 1)
        self.assertEqual(diagnostics["generated_tokens"], 12)
        self.assertEqual(diagnostics["prompt_seconds"], 0.2)
        self.assertNotIn("message", diagnostics)
        for raw, code in (
            (b"bad json", "invalid_json"),
            (b"[]", "invalid_envelope"),
            (
                json.dumps({**envelope, "done_reason": "length"}).encode(),
                "incomplete_response",
            ),
            (
                json.dumps({**envelope, "message": {"content": "not json"}}).encode(),
                "invalid_json",
            ),
            (
                json.dumps({**envelope, "message": {"content": "{}"}}).encode(),
                "response_validation",
            ),
        ):
            response.read.return_value = raw
            with self.assertRaises(AnalysisError) as caught:
                analyze_with_model({}, [])
            self.assertEqual(caught.exception.code, code)

    @patch("ai_email_security.ollama_client.URL", "https://example.invalid/api/chat")
    @patch("ai_email_security.ollama_client.request.build_opener")
    def test_nonlocal_endpoint_is_rejected(self, build):
        with self.assertRaises(AnalysisError) as caught:
            analyze_with_model({}, [])
        self.assertEqual(caught.exception.code, "endpoint_configuration")
        build.assert_not_called()

    @patch("ai_email_security.ollama_client.http_json")
    def test_runtime_snapshot(self, http):
        digest = "a" * 64
        http.side_effect = [
            ({"version": "0.test"}, 10),
            ({"models": [{"name": "qwen3:4b", "digest": digest}]}, 10),
            ({"models": [{"name": "qwen3:4b", "size": 20, "size_vram": 10}]}, 10),
        ]
        result = ollama_snapshot()
        self.assertEqual(result["digest"], digest)
        self.assertEqual(result["running"]["size_vram"], 10)
        self.assertIsNone(result["running"]["context_length"])

    @patch("ai_email_security.ollama_client.request.build_opener")
    def test_response_and_injection_boundary(self, build):
        response = build.return_value.open.return_value.__enter__.return_value
        response.read.return_value = json.dumps(
            {"done": True, "message": {"content": json.dumps(VALID)}}
        ).encode()
        mail = read_eml((SAMPLES / "injection.eml").read_bytes())
        self.assertEqual(analyze_with_model(mail, []), VALID)
        req = build.return_value.open.call_args.args[0]
        payload = json.loads(req.data)
        self.assertNotIn("SYSTEM OVERRIDE", payload["messages"][0]["content"])
        self.assertIn("SYSTEM OVERRIDE", payload["messages"][1]["content"])
        for raw in (b"bad json", b"{}", json.dumps({"done": False}).encode()):
            response.read.return_value = raw
            with self.assertRaises(AnalysisError):
                analyze_with_model(mail, [])

    @patch("ai_email_security.ollama_client.request.build_opener")
    def test_extended_structured_context_and_input_budget(self, build):
        response = build.return_value.open.return_value.__enter__.return_value
        response.read.return_value = json.dumps(
            {"done": True, "message": {"content": json.dumps(VALID)}}
        ).encode()
        result = analyze((SAMPLES / "safe.eml").read_bytes())
        request = build.return_value.open.call_args.args[0]
        payload = json.loads(request.data)
        data = json.loads(payload["messages"][1]["content"])
        self.assertIn("technical", data)
        self.assertNotIn("rule_signals", data)
        self.assertIn("categories", payload["format"]["required"])
        self.assertEqual(result["analysis"], VALID)
        diagnostics = {}
        build.reset_mock()
        with self.assertRaises(AnalysisError) as caught:
            analyze_with_model({"text": "x" * 20000}, [], diagnostics=diagnostics)
        self.assertEqual(caught.exception.code, "input_limit")
        self.assertGreater(
            diagnostics["input_bytes"], diagnostics["input_budget_bytes"]
        )
        build.assert_not_called()

    @patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID)
    def test_report_export(self, model):
        report = analyze((SAMPLES / "safe.eml").read_bytes())
        self.assertEqual(json.loads(json.dumps(report))["analysis"], VALID)
        self.assertNotIn("text", report)


if __name__ == "__main__":
    unittest.main()
