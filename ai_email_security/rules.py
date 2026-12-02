from .attachment_analysis import inspect_attachments
from .authentication import inspect_authentication
from .header_analysis import inspect_headers
from .progress import step
from .reputation import check_reputation
from .signals import signal_descriptions
from .url_analysis import inspect_urls


def inspect_technical(mail, *, reputation=False, progress=None):
    with step(progress, "headers"):
        headers, signals = inspect_headers(mail)
    with step(progress, "authentication"):
        authentication, auth_signals = inspect_authentication(mail)
    signals.extend(auth_signals)
    with step(progress, "urls"):
        urls, url_signals = inspect_urls(mail)
    signals.extend(url_signals)
    with step(progress if reputation else None, "reputation") as outcome:
        reputation_report, reputation_signals = check_reputation(
            urls, consent=reputation
        )
        if reputation_report["status"] in ("partial", "unavailable"):
            outcome["status"] = (
                "limited" if reputation_report["status"] == "partial" else "unavailable"
            )
    signals.extend(reputation_signals)
    with step(progress, "attachments"):
        attachments, attachment_signals = inspect_attachments(mail)
    signals.extend(attachment_signals)
    return {
        "headers": headers,
        "authentication": authentication,
        "urls": urls,
        "reputation": reputation_report,
        "attachments": attachments,
        "signals": signals,
    }


def find_signals(mail):
    return signal_descriptions(inspect_technical(mail))
