from pathlib import PurePath

from .authentication import inspect_authentication
from .header_analysis import inspect_headers
from .signals import signal, signal_descriptions
from .url_analysis import inspect_urls


def inspect_technical(mail):
    headers, signals = inspect_headers(mail)
    authentication, auth_signals = inspect_authentication(mail)
    signals.extend(auth_signals)
    urls, url_signals = inspect_urls(mail)
    signals.extend(url_signals)
    for attachment in mail.get("attachments", []):
        if PurePath(attachment["name"]).suffix.lower() in {
            ".exe",
            ".scr",
            ".js",
            ".vbs",
            ".bat",
            ".cmd",
            ".ps1",
            ".docm",
            ".xlsm",
            ".lnk",
        }:
            signals.append(
                signal(
                    "attachment.risky_extension",
                    "attachment",
                    "Potencjalnie ryzykowne rozszerzenie załącznika: "
                    + attachment["name"],
                    "attachment metadata",
                    "Sprawdzono tylko rozszerzenie; nie wykonano zawartości ani skanowania malware.",
                )
            )
    return {
        "headers": headers,
        "authentication": authentication,
        "urls": urls,
        "signals": signals,
    }


def find_signals(mail):
    return signal_descriptions(inspect_technical(mail))
