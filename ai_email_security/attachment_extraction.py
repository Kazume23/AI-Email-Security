import json
import os
import re
import subprocess
import sys

from .attachment_analysis import RISKY_EXTENSIONS
from .attachment_worker import result
from .config import ROOT, SETTINGS

STATUSES = {"extracted", "partial", "empty", "unsupported", "limited", "error"}


def extraction_kind(metadata):
    extension, kind, mime = (
        metadata[key] for key in ("extension", "detected_type", "mime")
    )
    if extension in RISKY_EXTENSIONS:
        return None
    if (
        kind == "text_like"
        and (
            extension in (".txt", ".csv")
            or not extension
            and mime in ("text/plain", "text/csv")
        )
        and mime in ("text/plain", "text/csv", "application/octet-stream")
    ):
        return "text"
    if (
        kind == "pdf"
        and extension == ".pdf"
        and mime in ("application/pdf", "application/octet-stream")
    ):
        return "pdf"
    if (
        kind == "zip"
        and extension == ".docx"
        and mime
        in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
            "application/octet-stream",
        )
    ):
        return "docx"
    return None


def worker_environment():
    allowed = ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "EMAIL_SECURITY_CONFIG")
    return {name: os.environ[name] for name in allowed if name in os.environ}


def run_worker(kind, payload, maximum):
    options = SETTINGS["attachments"]
    try:
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "ai_email_security.attachment_worker",
                kind,
                str(maximum),
            ],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=ROOT,
            env=worker_environment(),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            timeout=options["extract_timeout_seconds"],
            check=False,
        )
    except subprocess.TimeoutExpired:
        return result("limited", "timeout")
    except OSError:
        return result("error", "worker_unavailable")
    if process.returncode != 0 or len(process.stdout) > maximum * 12 + 512:
        return result("error", "worker_error")
    try:
        value = json.loads(process.stdout)
        if (
            not isinstance(value, dict)
            or set(value) != {"status", "reason", "text", "truncated"}
            or value["status"] not in STATUSES
            or not isinstance(value["text"], str)
            or len(value["text"]) > maximum
            or type(value["truncated"]) is not bool
            or value["truncated"] != (value["status"] == "partial")
            or (value["status"] not in ("extracted", "partial") and value["text"])
            or (
                value["reason"] is not None
                and (
                    not isinstance(value["reason"], str)
                    or not re.fullmatch(r"[a-z_]{1,64}", value["reason"])
                )
            )
        ):
            raise ValueError("Invalid worker response")
    except (ValueError, KeyError, TypeError, UnicodeError):
        return result("error", "invalid_worker_response")
    return value


class ExtractionBudget:
    def __init__(self, *, enabled=True):
        self.enabled = enabled
        self.options = SETTINGS["attachments"]
        self.attempted = 0
        self.remaining = self.options["extract_total_chars"]

    def extract(self, metadata, payload):
        value = self.recover(metadata, payload)
        text = value.pop("text")
        if text:
            metadata["extracted_text"] = text
            self.remaining -= len(text)
        metadata["extraction"] = {**value, "characters": len(text)}
        return metadata

    def recover(self, metadata, payload):
        if not self.enabled:
            return result("limited", "content_extraction_disabled")
        if payload is None:
            return result("unsupported", "unavailable_content")
        if not payload:
            return result("empty", "empty_file")
        kind = extraction_kind(metadata)
        if kind is None:
            return result("unsupported", "unsupported_format")
        if len(payload) > self.options["extract_file_bytes"]:
            return result("limited", "file_limit")
        if self.attempted >= self.options["extract_max_files"] or self.remaining <= 0:
            return result("limited", "message_extraction_budget")
        self.attempted += 1
        return run_worker(
            kind, payload, min(self.remaining, self.options["extract_chars"])
        )
