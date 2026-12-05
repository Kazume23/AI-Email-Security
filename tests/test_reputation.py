import base64
import hashlib
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler
from urllib.parse import parse_qs, urlsplit

from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import read_text
from ai_email_security.reputation import KEY_ENV, reputation_client
from ai_email_security.ollama_client import NoRedirect
from ai_email_security.rules import inspect_technical


def match(digest, threat="SOCIAL_ENGINEERING", attributes=None):
    return {
        "fullHash": base64.b64encode(digest).decode("ascii"),
        "fullHashDetails": [{"threatType": threat, "attributes": attributes or []}],
    }


class ReputationTests(unittest.TestCase):
    def setUp(self):
        reputation_client.cache_clear()

    def tearDown(self):
        reputation_client.cache_clear()

    def test_disabled_and_missing_key_do_not_contact_service(self):
        mail = read_text("Topic", "https://example.com/private?token=PRIVATE")
        with (
            patch("ai_email_security.reputation.request_hashes") as transport,
            patch.dict(os.environ, {KEY_ENV: ""}),
        ):
            self.assertEqual(
                inspect_technical(mail)["reputation"]["status"], "disabled"
            )
            result = inspect_technical(mail, reputation=True)
            self.assertEqual(result["reputation"]["error_code"], "missing_key")
            transport.assert_not_called()

    def test_reputation_requires_explicit_consent_even_with_key(self):
        mail = read_text("Topic", "https://example.com/private?token=PRIVATE")
        with (
            patch.dict(os.environ, {KEY_ENV: "test-key"}),
            patch("ai_email_security.reputation.request_hashes") as transport,
        ):
            for consent in (False, None, "yes", 1):
                self.assertEqual(
                    inspect_technical(mail, reputation=consent)["reputation"]["status"],
                    "disabled",
                )
            transport.assert_not_called()

    def test_reputation_does_not_follow_redirects_or_use_external_proxy(self):
        mail = read_text("Topic", "https://example.com/private?token=PRIVATE")
        with (
            patch.dict(os.environ, {KEY_ENV: "test-key"}),
            patch("ai_email_security.reputation.request.build_opener") as opener,
        ):
            opener.return_value.open.side_effect = HTTPError(
                "https://example.invalid",
                302,
                "redirect",
                {"Location": "https://example.invalid/"},
                None,
            )
            report = inspect_technical(mail, reputation=True)["reputation"]
            self.assertEqual(report["status"], "unavailable")
            self.assertEqual(report["items"][0]["error_code"], "http_error")
            proxy, redirect = opener.call_args.args
            self.assertIsInstance(proxy, ProxyHandler)
            self.assertEqual(proxy.proxies, {})
            self.assertIsInstance(redirect, NoRedirect)
            req = opener.return_value.open.call_args.args[0]
            self.assertNotIn("PRIVATE", req.full_url)
            self.assertNotIn("test-key", req.full_url)
            self.assertEqual(req.get_method(), "GET")
            self.assertEqual(opener.return_value.open.call_count, 1)

    def test_unsolicited_reputation_hash_is_not_accepted(self):
        mail = read_text("Topic", "https://example.com/")
        unrelated = hashlib.sha256(b"example.org/").digest()
        with (
            patch.dict(os.environ, {KEY_ENV: "test-key"}),
            patch(
                "ai_email_security.reputation.request_hashes",
                return_value={"cacheDuration": "60s", "fullHashes": [match(unrelated)]},
            ),
        ):
            report = inspect_technical(mail, reputation=True)["reputation"]
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["items"][0]["error_code"], "invalid_response")

    def test_only_domain_hash_prefix_sent_exact_full_hash_matched_and_cached(self):
        mail = read_text("Topic", "https://private.example.com/path?token=PRIVATE")
        digest = hashlib.sha256(b"example.com/").digest()
        collision = digest[:4] + bytes(28)
        response = {
            "cacheDuration": "120s",
            "fullHashes": [match(digest), match(collision, "MALWARE")],
        }
        with (
            patch.dict(os.environ, {KEY_ENV: "test-key"}),
            patch("ai_email_security.reputation.request.build_opener") as opener,
        ):
            http = opener.return_value.open.return_value.__enter__.return_value
            http.read.return_value = json.dumps(response).encode()
            report = inspect_technical(mail, reputation=True)
            req = opener.return_value.open.call_args.args[0]
            params = parse_qs(urlsplit(req.full_url).query)
            self.assertEqual(
                urlsplit(req.full_url).netloc, "safebrowsing.googleapis.com"
            )
            self.assertEqual(set(params), {"hashPrefixes"})
            prefix = params["hashPrefixes"][0]
            self.assertEqual(
                base64.urlsafe_b64decode(prefix + "=" * (-len(prefix) % 4)), digest[:4]
            )
            self.assertNotIn("PRIVATE", req.full_url)
            self.assertNotIn("example.com", req.full_url)
            self.assertNotIn("test-key", req.full_url)
            self.assertEqual(
                report["reputation"]["items"][0]["threat_types"], ["SOCIAL_ENGINEERING"]
            )
            self.assertNotIn("PRIVATE", str(report))
            self.assertIn(
                "reputation.google_match", {item["id"] for item in report["signals"]}
            )
            inspect_technical(mail, reputation=True)
            opener.return_value.open.assert_called_once()

    def test_no_match_unknown_detail_quota_and_network_error_are_distinct(self):
        mail = read_text("Topic", "https://example.com/")
        digest = hashlib.sha256(b"example.com/").digest()
        scenarios = [
            ({"cacheDuration": "60s", "fullHashes": []}, "no_match"),
            (
                {
                    "cacheDuration": "60s",
                    "fullHashes": [match(digest, attributes=["CANARY"])],
                },
                "unknown_detail",
            ),
            ({"unexpected": True}, "unavailable"),
        ]
        with patch.dict(os.environ, {KEY_ENV: "test-key"}):
            for response, status in scenarios:
                reputation_client.cache_clear()
                with patch(
                    "ai_email_security.reputation.request_hashes", return_value=response
                ):
                    result = inspect_technical(mail, reputation=True)
                    self.assertEqual(result["reputation"]["items"][0]["status"], status)
                    self.assertNotIn(
                        "reputation.google_match",
                        {item["id"] for item in result["signals"]},
                    )
            reputation_client.cache_clear()
            with patch("ai_email_security.reputation.request.build_opener") as opener:
                opener.return_value.open.side_effect = HTTPError(
                    "https://example.invalid", 429, "private", {}, None
                )
                item = inspect_technical(mail, reputation=True)["reputation"]["items"][
                    0
                ]
                self.assertEqual(item["error_code"], "quota_exceeded")
                self.assertNotIn("private", str(item))
            reputation_client.cache_clear()
            with patch("ai_email_security.reputation.request.build_opener") as opener:
                opener.return_value.open.side_effect = URLError("private")
                item = inspect_technical(mail, reputation=True)["reputation"]["items"][
                    0
                ]
                self.assertEqual(item["error_code"], "network_error")
                self.assertNotIn("private", str(item))
            reputation_client.cache_clear()
            with (
                patch("ai_email_security.reputation.request.build_opener") as opener,
                patch.dict(SETTINGS["reputation"], {"response_bytes": 20}),
            ):
                response = opener.return_value.open.return_value.__enter__.return_value
                response.read.return_value = b"x" * 21
                item = inspect_technical(mail, reputation=True)["reputation"]["items"][
                    0
                ]
                self.assertEqual(item["error_code"], "response_limit")

    def test_request_limit_does_not_repeat_network_operations(self):
        with (
            patch.dict(os.environ, {KEY_ENV: "test-key"}),
            patch.dict(SETTINGS["reputation"], {"requests_per_minute": 1}),
            patch(
                "ai_email_security.reputation.request_hashes",
                return_value={"cacheDuration": "60s"},
            ) as transport,
        ):
            first = inspect_technical(
                read_text("Topic", "https://example.com"), reputation=True
            )
            second = inspect_technical(
                read_text("Topic", "https://example.org"), reputation=True
            )
            self.assertEqual(first["reputation"]["items"][0]["status"], "no_match")
            self.assertEqual(
                second["reputation"]["items"][0]["error_code"], "rate_limited"
            )
            transport.assert_called_once()
