import re
from email.utils import getaddresses

from .signals import signal

IDENTITY_HEADERS = ("From", "Reply-To", "Return-Path", "Sender")
OBSERVED_HEADERS = (
    *IDENTITY_HEADERS,
    "Message-ID",
    "Received",
    "Authentication-Results",
    "Received-SPF",
    "DKIM-Signature",
)
ADDRESS_LIMITATION = "Domeny i adresy mogą różnić się w legalnej korespondencji, np. przy pośrednikach pocztowych. Obserwacja nie potwierdza podszywania."


def domain_of(address):
    if (
        not isinstance(address, str)
        or address.count("@") != 1
        or any(character.isspace() or ord(character) < 32 for character in address)
    ):
        return None
    local, domain = address.rsplit("@", 1)
    if not local or not domain:
        return None
    try:
        return domain.rstrip(".").encode("idna").decode("ascii").casefold() or None
    except UnicodeError:
        return None


def mailbox(value):
    parsed = [
        (name, address, domain_of(address))
        for name, address in getaddresses([value])
        if address
    ]
    return parsed[0] if len(parsed) == 1 and parsed[0][2] else None


def inspect_headers(mail):
    headers = mail.get("headers", {})
    if mail.get("input_kind") == "pasted":
        return {
            "status": "unavailable",
            "present": [],
            "missing": list(OBSERVED_HEADERS),
            "received_count": None,
            "trust": "not_verified",
        }, []
    present = [name for name in OBSERVED_HEADERS if headers.get(name)]
    counts = mail.get("header_counts", {})
    result = {
        "status": "observed",
        "present": present,
        "missing": [name for name in OBSERVED_HEADERS if name not in present],
        "received_count": counts.get("Received", int(bool(headers.get("Received")))),
        "trust": "declared_headers_only",
    }
    signals = []
    parsed = {}
    for name in IDENTITY_HEADERS:
        value = headers.get(name, "")
        if not value or (name == "Return-Path" and value.strip() == "<>"):
            continue
        parsed[name] = mailbox(value)
        if parsed[name] is None:
            signals.append(
                signal(
                    "header.ambiguous_address",
                    "header",
                    "Nie można jednoznacznie odczytać adresu w nagłówku.",
                    name,
                    ADDRESS_LIMITATION,
                )
            )
    duplicate = [
        name for name in (*IDENTITY_HEADERS, "Message-ID") if counts.get(name, 0) > 1
    ]
    if duplicate:
        signals.append(
            signal(
                "header.repeated_identity",
                "header",
                "Wielokrotny nagłówek identyfikujący nadawcę lub wiadomość.",
                ", ".join(duplicate),
                "Niektóre wiadomości mogą mieć nietypową strukturę; nie zweryfikowano źródła.",
            )
        )
    sender = parsed.get("From")
    if sender is None:
        return result, signals
    display, address, domain = sender
    reply = parsed.get("Reply-To")
    if reply and reply[1].casefold() != address.casefold():
        signals.append(
            signal(
                "sender.reply_to_mismatch",
                "sender",
                "Adres Reply-To różni się od adresu nadawcy.",
                "From, Reply-To",
                ADDRESS_LIMITATION,
            )
        )
    for name, identifier in (
        ("Sender", "sender.sender_domain_mismatch"),
        ("Return-Path", "sender.return_path_domain_mismatch"),
    ):
        other = parsed.get(name)
        if other and other[2] != domain:
            signals.append(
                signal(
                    identifier,
                    "sender",
                    f"Domena {name} różni się od domeny From.",
                    f"From, {name}",
                    ADDRESS_LIMITATION,
                )
            )
    embedded_addresses = [
        item for item in re.findall(r"[^\s<>]+@[^\s<>]+", display) if domain_of(item)
    ]
    if any(item.casefold() != address.casefold() for item in embedded_addresses):
        signals.append(
            signal(
                "sender.display_address_mismatch",
                "sender",
                "Nazwa wyświetlana zawiera inny adres niż rzeczywisty From.",
                "From",
                ADDRESS_LIMITATION,
            )
        )
    message_id = headers.get("Message-ID", "").strip().strip("<>")
    message_domain = domain_of(message_id)
    if message_domain and message_domain != domain:
        signals.append(
            signal(
                "header.message_id_domain_mismatch",
                "header",
                "Domena identyfikatora wiadomości różni się od From.",
                "Message-ID, From",
                ADDRESS_LIMITATION,
            )
        )
    return result, signals
