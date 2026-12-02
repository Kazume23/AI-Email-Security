import json
import re
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser

from .config import SETTINGS
from .language import detect_language

MAX_BYTES = SETTINGS["limits"]["file_bytes"]
MAX_TEXT = SETTINGS["limits"]["text_chars"]
HEADER_NAMES = (
    "Subject",
    "From",
    "To",
    "Reply-To",
    "Date",
    "Message-ID",
    "Return-Path",
    "Authentication-Results",
    "Sender",
    "Received",
    "Received-SPF",
    "DKIM-Signature",
)


class InputError(ValueError):
    pass


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text, self.links, self.hidden = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        if tag in ("p", "br", "div", "li"):
            self.text.append("\n")
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href" and v)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def normalized_message(headers, body, links=(), attachments=(), *, input_kind):
    body = body.strip()
    if len(body) + len(str(headers.get("Subject", ""))) > MAX_TEXT:
        raise InputError(
            f"Wiadomość przekracza limit: {MAX_TEXT} znaków danych do analizy."
        )
    values, counts = normalized_headers(headers)
    result = {
        "headers": values,
        "header_counts": counts,
        "text": body,
        "links": sorted(set(links) | set(re.findall(r"https?://[^\s<>\"\']+", body))),
        "attachments": list(attachments),
        "input_kind": input_kind,
        "language": detect_language(str(headers.get("Subject", "")), body),
    }
    if len(json.dumps(result, ensure_ascii=False)) > MAX_TEXT:
        raise InputError(
            f"Wiadomość przekracza limit: {MAX_TEXT} znaków danych do analizy."
        )
    return result


def normalized_headers(source):
    values, counts = {}, {}
    for name in HEADER_NAMES:
        if hasattr(source, "get_all"):
            entries = source.get_all(name, [])
        else:
            entries = [source[name]] if name in source and source[name] else []
        values[name] = "\n".join(str(entry) for entry in entries)
        if entries:
            counts[name] = len(entries)
    return values, counts


def read_text(subject, body):
    if not isinstance(subject, str) or not isinstance(body, str):
        raise InputError("Temat i treść muszą być tekstem.")
    if not subject.strip() and not body.strip():
        raise InputError("Wklej temat lub treść wiadomości.")
    if len(subject) + len(body) > MAX_TEXT:
        raise InputError(
            f"Wiadomość przekracza limit: {MAX_TEXT} znaków danych do analizy."
        )
    return normalized_message({"Subject": subject}, body, input_kind="pasted")


def read_eml(raw):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
        raise InputError("Plik jest pusty lub przekracza limit 5 MB.")
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        if not list(msg.keys()) or any(p.defects for p in msg.walk()):
            raise InputError("Uszkodzony lub nieprawidłowy plik EML.")
        texts, links, attachments = [], [], []

        def visit(part):
            if (
                part.get_content_disposition() == "attachment"
                or part.get_filename()
                or part.get_content_type() == "message/rfc822"
            ):
                payload = part.get_payload(decode=True)
                attachments.append(
                    {
                        "name": part.get_filename() or "(bez nazwy)",
                        "mime": part.get_content_type(),
                        "size_bytes": len(payload)
                        if payload is not None
                        else len(part.as_bytes()),
                    }
                )
                return
            if part.is_multipart():
                for child in part.iter_parts():
                    visit(child)
            elif part.get_content_type() in ("text/plain", "text/html"):
                body = part.get_content()
                if part.get_content_type() == "text/html":
                    parser = HTMLText()
                    parser.feed(body)
                    links.extend(parser.links)
                    body = "".join(parser.text)
                texts.append(body)

        visit(msg)
        return normalized_message(
            msg, "\n".join(texts), links, attachments, input_kind="eml"
        )
    except InputError:
        raise
    except (ValueError, LookupError, TypeError, RecursionError) as exc:
        raise InputError(
            "Nie można odczytać kodowania lub struktury wiadomości."
        ) from exc
