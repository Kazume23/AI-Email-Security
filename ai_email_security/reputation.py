import base64
import binascii
import hashlib
import http.client
import json
import os
import re
from collections import OrderedDict, deque
from datetime import datetime, timezone
from functools import lru_cache
from threading import Lock
from time import monotonic
from urllib import error, request
from urllib.parse import urlencode

from . import __version__
from .config import SETTINGS
from .ollama_client import NoRedirect
from .signals import signal
from .url_analysis import host_domains, normalize_host

PROVIDER = "Google Safe Browsing"
ENDPOINT = "https://safebrowsing.googleapis.com/v5/hashes:search"
KEY_ENV = "EMAIL_SECURITY_SAFE_BROWSING_KEY"
THREAT_TYPES = {
    "MALWARE",
    "SOCIAL_ENGINEERING",
    "UNWANTED_SOFTWARE",
    "POTENTIALLY_HARMFUL_APPLICATION",
}
NOTICE = "Opcjonalna usługa Google Safe Browsing (tylko użytek niekomercyjny). Przesyłamy 4-bajtowe prefiksy hashy samych domen; usługa otrzymuje też dane połączenia. Nie weryfikujemy pełnego URL. Dokładność i wiarygodność usługi nie są gwarantowane, a brak dopasowania nie potwierdza bezpieczeństwa."


class ReputationError(RuntimeError):
    pass


def encoded_prefix(prefix):
    return base64.urlsafe_b64encode(prefix).decode("ascii").rstrip("=")


def request_hashes(prefixes, key):
    options = SETTINGS["reputation"]
    if (
        not prefixes
        or len(prefixes) > 30
        or any(len(prefix) != 4 for prefix in prefixes)
    ):
        raise ReputationError("invalid_query")
    query = urlencode(
        {"hashPrefixes": [encoded_prefix(prefix) for prefix in sorted(prefixes)]},
        doseq=True,
    )
    req = request.Request(
        f"{ENDPOINT}?{query}",
        headers={
            "Accept": "application/json",
            "X-Goog-Api-Key": key,
            "User-Agent": f"AI-Email-Security/{__version__}",
        },
        method="GET",
    )
    try:
        with request.build_opener(request.ProxyHandler({}), NoRedirect()).open(
            req, timeout=options["timeout_seconds"]
        ) as response:
            data = response.read(options["response_bytes"] + 1)
    except error.HTTPError as exc:
        code = (
            "quota_exceeded"
            if exc.code == 429
            else "access_denied"
            if exc.code in (401, 403)
            else "http_error"
        )
        raise ReputationError(code) from exc
    except (OSError, http.client.HTTPException, ValueError):
        raise ReputationError("network_error") from None
    if len(data) > options["response_bytes"]:
        raise ReputationError("response_limit")
    try:
        return json.loads(data)
    except (ValueError, UnicodeError):
        raise ReputationError("invalid_response") from None


def decode_full_hash(value):
    if not isinstance(value, str):
        raise ValueError("Invalid full hash")
    decoded = base64.b64decode(
        value + "=" * (-len(value) % 4), altchars=b"-_", validate=True
    )
    if len(decoded) != 32:
        raise ValueError("Invalid full hash length")
    return decoded


def parse_response(response, prefixes):
    try:
        duration = response["cacheDuration"]
        if not isinstance(duration, str) or not re.fullmatch(
            r"\d{1,12}(?:\.\d{1,9})?s", duration
        ):
            raise ValueError("Invalid cache duration")
        ttl = min(float(duration[:-1]), 1800)
        matches = {prefix: {} for prefix in prefixes}
        full_hashes = response.get("fullHashes", [])
        if not isinstance(full_hashes, list):
            raise ValueError("Invalid hash list")
        for item in full_hashes:
            digest = decode_full_hash(item["fullHash"])
            if digest[:4] not in matches:
                raise ValueError("Unrequested hash prefix")
            details = item["fullHashDetails"]
            if not isinstance(details, list):
                raise ValueError("Invalid threat details")
            recognized = {
                detail["threatType"]
                for detail in details
                if isinstance(detail, dict)
                and isinstance(detail.get("threatType"), str)
                and detail["threatType"] in THREAT_TYPES
                and detail.get("attributes", []) == []
            }
            matches[digest[:4]].setdefault(digest, set()).update(recognized)
        return matches, ttl
    except (ValueError, KeyError, TypeError, binascii.Error, AttributeError):
        raise ReputationError("invalid_response") from None


class ReputationClient:
    def __init__(self):
        self.cache = OrderedDict()
        self.requests = deque()
        self.lock = Lock()

    def lookup(self, digests, key):
        options = SETTINGS["reputation"]
        prefixes = {digest[:4] for digest in digests}
        with self.lock:
            now = monotonic()
            entries = {}
            for prefix in prefixes:
                entry = self.cache.get(prefix)
                if entry and entry[0] > now:
                    entries[prefix] = entry
                    self.cache.move_to_end(prefix)
                else:
                    self.cache.pop(prefix, None)
            missing = prefixes - entries.keys()
            failure = None
            while self.requests and now - self.requests[0] >= 60:
                self.requests.popleft()
            if missing and len(self.requests) >= options["requests_per_minute"]:
                failure = "rate_limited"
            elif missing:
                self.requests.append(now)
                try:
                    matches, ttl = parse_response(request_hashes(missing, key), missing)
                    expires = monotonic() + ttl
                    observed = datetime.now(timezone.utc).isoformat()
                    for prefix, values in matches.items():
                        entry = expires, observed, values
                        entries[prefix] = entry
                        self.cache[prefix] = entry
                    while len(self.cache) > options["cache_entries"]:
                        self.cache.popitem(last=False)
                except ReputationError as exc:
                    failure = str(exc)
            results = {}
            for digest in digests:
                entry = entries.get(digest[:4])
                if entry is None:
                    results[digest] = {
                        "status": "unavailable",
                        "error_code": failure,
                        "threat_types": None,
                        "checked_at": None,
                    }
                    continue
                _, observed, matches = entry
                types = matches.get(digest)
                status = (
                    "no_match"
                    if types is None
                    else "match"
                    if types
                    else "unknown_detail"
                )
                results[digest] = {
                    "status": status,
                    "error_code": None,
                    "threat_types": sorted(types) if types is not None else [],
                    "checked_at": observed,
                }
            return results


@lru_cache(maxsize=1)
def reputation_client():
    return ReputationClient()


def eligible_domains(urls):
    domains = set()
    for item in urls["items"]:
        domain = item.get("registered_domain")
        if not isinstance(domain, str) or item.get("status") != "parsed":
            continue
        normalized = normalize_host(domain)
        if normalized == (domain, False) and host_domains(domain)[0] == domain:
            domains.add(domain)
    return sorted(domains)


def check_reputation(urls, consent=False):
    report = {
        "provider": PROVIDER,
        "mode": "registered_domain_hash_prefix",
        "status": "disabled",
        "items": [],
        "limitations": NOTICE,
    }
    if consent is not True:
        return report, []
    domains = eligible_domains(urls)
    if not domains:
        report["status"] = "no_eligible_domains"
        return report, []
    max_domains = SETTINGS["reputation"]["max_domains"]
    if type(max_domains) is not int or not 1 <= max_domains <= 30:
        report.update(status="unavailable", error_code="invalid_configuration")
        return report, []
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        report.update(status="unavailable", error_code="missing_key")
        return report, []
    if len(key) > 256 or any(
        ord(character) < 33 or ord(character) > 126 for character in key
    ):
        report.update(status="unavailable", error_code="invalid_key")
        return report, []
    selected = {
        domain: hashlib.sha256((domain + "/").encode("ascii")).digest()
        for domain in domains[:max_domains]
    }
    results = reputation_client().lookup(list(selected.values()), key)
    findings = []
    for domain, digest in selected.items():
        item = {"domain": domain, **results[digest]}
        report["items"].append(item)
        if item["status"] == "match":
            findings.append(
                signal(
                    "reputation.google_match",
                    "reputation",
                    "Google Safe Browsing zwróciło dopasowanie dla domeny.",
                    domain,
                    NOTICE,
                )
            )
    report["skipped_domains"] = len(domains) - len(selected)
    report["status"] = (
        "checked"
        if all(item["status"] != "unavailable" for item in report["items"])
        and not report["skipped_domains"]
        else "partial"
        if any(item["status"] != "unavailable" for item in report["items"])
        else "unavailable"
    )
    return report, findings
