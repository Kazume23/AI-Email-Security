import codecs
import hashlib
from pathlib import PurePosixPath

from .config import SETTINGS
from .signals import signal

RISKY_EXTENSIONS = {
    ".exe",
    ".scr",
    ".js",
    ".vbs",
    ".bat",
    ".cmd",
    ".ps1",
    ".docm",
    ".xlsm",
    ".pptm",
    ".lnk",
    ".msi",
    ".com",
    ".hta",
    ".jse",
    ".vbe",
}
EXTENSION_TYPES = {
    ".pdf": "pdf",
    ".zip": "zip",
    ".docx": "zip",
    ".xlsx": "zip",
    ".pptx": "zip",
    ".docm": "zip",
    ".xlsm": "zip",
    ".pptm": "zip",
    ".odt": "zip",
    ".doc": "ole",
    ".xls": "ole",
    ".ppt": "ole",
    ".msi": "ole",
    ".exe": "pe",
    ".scr": "pe",
    ".dll": "pe",
    ".png": "png",
    ".jpeg": "jpeg",
    ".jpg": "jpeg",
    ".gif": "gif",
    ".rtf": "rtf",
    ".txt": "text_like",
    ".csv": "text_like",
}
MIME_TYPES = {
    "application/pdf": "pdf",
    "application/zip": "zip",
    "application/x-msdownload": "pe",
    "application/x-dosexec": "pe",
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/gif": "gif",
    "application/rtf": "rtf",
    "text/rtf": "rtf",
    "text/plain": "text_like",
    "text/csv": "text_like",
    "application/msword": "ole",
    "application/vnd.ms-excel": "ole",
    "application/vnd.ms-powerpoint": "ole",
}
SIGNATURES = (
    (b"%PDF-", "pdf", "application/pdf"),
    (b"PK\x03\x04", "zip", "application/zip"),
    (b"PK\x05\x06", "zip", "application/zip"),
    (b"MZ", "pe", "application/x-dosexec"),
    (b"\x7fELF", "elf", "application/x-elf"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "ole", "application/x-ole-storage"),
    (b"\x89PNG\r\n\x1a\n", "png", "image/png"),
    (b"\xff\xd8\xff", "jpeg", "image/jpeg"),
    (b"GIF8", "gif", "image/gif"),
    (b"{\\rtf", "rtf", "application/rtf"),
)
ATTACHMENT_LIMITATION = "Rozpoznanie typu jest statyczne i może być niepełne. Nie uruchomiono pliku i nie przeprowadzono skanowania malware."


def text_encoding(payload):
    if payload.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "utf-32"
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    return "utf-8-sig"


def signature_type(payload):
    sample = payload[: SETTINGS["attachments"]["signature_bytes"]]
    for prefix, kind, mime in SIGNATURES:
        if sample.startswith(prefix):
            return kind, mime, "signature"
    if sample:
        try:
            text = codecs.getincrementaldecoder(text_encoding(sample))(
                errors="strict"
            ).decode(sample, final=len(sample) == len(payload))
            if text and all(
                character.isprintable() or character in "\r\n\t" for character in text
            ):
                return "text_like", "text/plain", "text_heuristic"
        except UnicodeError:
            pass
    return "unknown", None, "unknown"


def attachment_metadata(name, mime, payload):
    extension = PurePosixPath(name.replace("\\", "/")).suffix.casefold()
    kind, detected_mime, evidence = (
        signature_type(payload) if payload is not None else ("unknown", None, "unknown")
    )
    return {
        "name": name,
        "mime": mime,
        "extension": extension,
        "size_bytes": len(payload) if payload is not None else None,
        "sha256": hashlib.sha256(payload).hexdigest() if payload is not None else None,
        "detected_type": kind,
        "detected_mime": detected_mime,
        "type_evidence": evidence,
        "decode_status": "decoded" if payload is not None else "unavailable",
    }


def expected_mime_type(mime):
    if (
        mime.startswith("application/vnd.openxmlformats-officedocument.")
        or "macroenabled" in mime
    ):
        return "zip"
    return MIME_TYPES.get(mime)


def inspect_attachment(item, index):
    findings = []
    extension, kind, mime = item["extension"], item["detected_type"], item["mime"]
    source = f"attachment[{index}]"

    def note(identifier, description):
        findings.append(
            signal(identifier, "attachment", description, source, ATTACHMENT_LIMITATION)
        )

    if extension in RISKY_EXTENSIONS:
        note(
            "attachment.risky_extension",
            "Potencjalnie ryzykowne rozszerzenie załącznika: " + item["name"],
        )
    if kind in ("pe", "elf"):
        note(
            "attachment.executable_signature",
            "Załącznik ma sygnaturę typową dla pliku wykonywalnego.",
        )
    expected_extension = EXTENSION_TYPES.get(extension)
    if kind != "unknown" and expected_extension and expected_extension != kind:
        note(
            "attachment.extension_mismatch",
            "Sygnatura lub cechy tekstowe nie odpowiadają rozszerzeniu załącznika.",
        )
    expected_mime = expected_mime_type(mime)
    if kind != "unknown" and expected_mime and expected_mime != kind:
        note(
            "attachment.mime_mismatch",
            "Rozpoznany typ nie odpowiada deklarowanemu MIME załącznika.",
        )
    return findings


def inspect_attachments(mail):
    items = mail.get("attachments", [])
    findings = []
    for index, item in enumerate(items, start=1):
        findings.extend(inspect_attachment(item, index))
    return {
        "status": "unavailable" if mail.get("input_kind") == "pasted" else "observed",
        "count": None if mail.get("input_kind") == "pasted" else len(items),
        "items": public_attachment_metadata(items),
        "limitations": ATTACHMENT_LIMITATION,
    }, findings


def public_attachment_metadata(items):
    return [
        {key: value for key, value in item.items() if key != "extracted_text"}
        for item in items
    ]
