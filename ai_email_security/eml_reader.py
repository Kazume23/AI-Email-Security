import json
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser

from .config import SETTINGS
from .attachment_analysis import attachment_metadata, public_attachment_metadata
from .attachment_extraction import ExtractionBudget
from .language import detect_language
from .progress import step
from .url_analysis import discover_http_urls, visible_hostname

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
        self.link_labels, self.anchor, self.unlinked_text = [], None, []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        if self.hidden:
            return
        if tag in ("p", "br", "div", "li"):
            self.text.append("\n")
            if self.anchor is None:
                self.unlinked_text.append("\n")
        if tag == "a":
            self.finish_anchor()
            target = next(
                (value for name, value in attrs if name == "href" and value), None
            )
            if target:
                self.links.append(target)
                self.unlinked_text.append("\n")
                self.anchor = (target, [])

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.hidden:
            self.hidden -= 1
        elif tag == "a" and not self.hidden:
            self.finish_anchor()

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)
            if self.anchor is not None:
                self.anchor[1].append(data)
            else:
                self.unlinked_text.append(data)

    def finish_anchor(self):
        if self.anchor is not None:
            target, fragments = self.anchor
            visible = visible_hostname("".join(fragments))
            if visible:
                self.link_labels.append({"target": target, "visible_host": visible})
            self.anchor = None
            self.unlinked_text.append("\n")

    def close(self):
        super().close()
        self.finish_anchor()
        self.links.extend(discover_http_urls("".join(self.unlinked_text)))


def normalized_message(
    headers,
    body,
    links=(),
    attachments=(),
    *,
    input_kind,
    link_labels=(),
    progress=None,
):
    body = body.strip()
    if len(body) + len(str(headers.get("Subject", ""))) > MAX_TEXT:
        raise InputError(
            f"Wiadomość przekracza limit: {MAX_TEXT} znaków danych do analizy."
        )
    values, counts = normalized_headers(headers)
    all_links = set(links) | set(discover_http_urls(values["Subject"]))
    if input_kind == "pasted":
        all_links.update(discover_http_urls(body))
    all_links = sorted(all_links)
    if (
        len(all_links) > SETTINGS["urls"]["max_links"]
        or len(link_labels) > SETTINGS["urls"]["max_links"]
    ):
        raise InputError("Wiadomość zawiera zbyt wiele odnośników do analizy.")
    with step(progress, "language"):
        language = detect_language(values["Subject"], body)
    result = {
        "headers": values,
        "header_counts": counts,
        "text": body,
        "links": all_links,
        "link_labels": list(link_labels),
        "attachments": list(attachments),
        "input_kind": input_kind,
        "language": language,
    }
    base = {**result, "attachments": public_attachment_metadata(result["attachments"])}
    if len(json.dumps(base, ensure_ascii=False)) > MAX_TEXT:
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


def read_text(subject, body, *, progress=None):
    if not isinstance(subject, str) or not isinstance(body, str):
        raise InputError("Temat i treść muszą być tekstem.")
    if not subject.strip() and not body.strip():
        raise InputError("Wklej temat lub treść wiadomości.")
    if len(subject) + len(body) > MAX_TEXT:
        raise InputError(
            f"Wiadomość przekracza limit: {MAX_TEXT} znaków danych do analizy."
        )
    return normalized_message(
        {"Subject": subject}, body, input_kind="pasted", progress=progress
    )


def read_eml(raw, *, progress=None, extract_attachment_text=True):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
        raise InputError("Plik jest pusty lub przekracza limit 5 MB.")
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        if not list(msg.keys()) or msg.defects:
            raise InputError("Uszkodzony lub nieprawidłowy plik EML.")
        texts, links, attachments, link_labels = [], [], [], []
        extractor = ExtractionBudget(enabled=extract_attachment_text)
        stack, visited = [(msg, 0)], 0
        while stack:
            part, depth = stack.pop()
            visited += 1
            if (
                visited > SETTINGS["limits"]["mime_parts"]
                or depth > SETTINGS["limits"]["mime_depth"]
            ):
                raise InputError(
                    "Wiadomość przekracza limit części lub zagnieżdżenia MIME."
                )
            if part.defects:
                raise InputError("Uszkodzona struktura MIME.")
            if (
                part.get_content_disposition() == "attachment"
                or part.get_filename()
                or part.get_content_type() == "message/rfc822"
            ):
                if len(attachments) >= SETTINGS["attachments"]["max_count"]:
                    raise InputError("Wiadomość przekracza limit liczby załączników.")
                payload = part.get_payload(decode=True)
                payload = None if part.defects else payload
                with step(progress, "attachment_extraction") as outcome:
                    metadata = attachment_metadata(
                        part.get_filename() or "(bez nazwy)",
                        part.get_content_type(),
                        payload,
                    )
                    attachment = extractor.extract(metadata, payload)
                    attachments.append(attachment)
                    extraction_status = attachment["extraction"]["status"]
                    if extraction_status in ("partial", "unsupported", "limited"):
                        outcome["status"] = "limited"
                    elif extraction_status == "error":
                        outcome["status"] = "error"
                continue
            if part.is_multipart():
                children = part.get_payload()
                if (
                    visited + len(stack) + len(children)
                    > SETTINGS["limits"]["mime_parts"]
                ):
                    raise InputError("Wiadomość przekracza limit części MIME.")
                stack.extend((child, depth + 1) for child in reversed(children))
            elif part.get_content_type() in ("text/plain", "text/html"):
                body = part.get_content()
                if part.defects:
                    raise InputError("Uszkodzone kodowanie części tekstowej.")
                if part.get_content_type() == "text/html":
                    parser = HTMLText()
                    parser.feed(body)
                    parser.close()
                    links.extend(parser.links)
                    link_labels.extend(parser.link_labels)
                    body = "".join(parser.text)
                else:
                    links.extend(discover_http_urls(body))
                texts.append(body)
        return normalized_message(
            msg,
            "\n".join(texts),
            links,
            attachments,
            input_kind="eml",
            link_labels=link_labels,
            progress=progress,
        )
    except InputError:
        raise
    except (ValueError, LookupError, TypeError, RecursionError) as exc:
        raise InputError(
            "Nie można odczytać kodowania lub struktury wiadomości."
        ) from exc
