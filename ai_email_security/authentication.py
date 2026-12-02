import re

from .signals import signal

METHODS = ("spf", "dkim", "dmarc")
RESULTS = {
    "pass",
    "fail",
    "softfail",
    "neutral",
    "none",
    "temperror",
    "permerror",
    "policy",
}
AUTH_LIMITATION = "To deklaracja z dostarczonego nagłówka, który może być fałszywy lub odnosić się do innego etapu przesyłania. Nie wykonano niezależnej weryfikacji."


def header_sections(value):
    sections, fragment = [], []
    quoted, escaped, comments = False, False, 0
    for character in value:
        if escaped:
            if not comments:
                fragment.append(character)
            escaped = False
            continue
        if character == "\\" and (quoted or comments):
            escaped = True
            if not comments:
                fragment.append(character)
            continue
        if comments:
            comments += int(character == "(") - int(character == ")")
            continue
        if character == '"':
            quoted = not quoted
        if not quoted and character == "(":
            comments = 1
            fragment.append(" ")
        elif not quoted and character == ";":
            sections.append("".join(fragment))
            fragment = []
        else:
            fragment.append(character)
    if quoted or comments or escaped:
        return None
    return [*sections, "".join(fragment)]


def declared_results(headers):
    entries = {method: [] for method in METHODS}
    unparsed = set()
    for value in headers.get("Authentication-Results", "").splitlines():
        sections = header_sections(value)
        if not sections or len(sections) < 2 or not sections[0].strip():
            unparsed.add("Authentication-Results")
            continue
        for section in sections[1:]:
            match = re.match(
                r"\s*(spf|dkim|dmarc)(?:/\d+)?\s*=\s*([a-z]+)\b",
                section,
                flags=re.IGNORECASE,
            )
            if match:
                method, result = (part.casefold() for part in match.groups())
                entries[method].append(
                    (
                        "Authentication-Results",
                        result if result in RESULTS else "unrecognized",
                    )
                )
    for value in headers.get("Received-SPF", "").splitlines():
        sections = header_sections(value)
        match = (
            re.match(r"\s*([a-z]+)\b", sections[0], re.IGNORECASE) if sections else None
        )
        if not match:
            unparsed.add("Received-SPF")
            continue
        result = match.group(1).casefold()
        entries["spf"].append(
            (
                "Received-SPF",
                result if result in RESULTS - {"policy"} else "unrecognized",
            )
        )
    return entries, sorted(unparsed)


def inspect_authentication(mail):
    headers = mail.get("headers", {})
    unavailable = mail.get("input_kind") == "pasted"
    entries, unparsed = (
        declared_results(headers)
        if not unavailable
        else ({method: [] for method in METHODS}, [])
    )
    has_header = any(
        headers.get(name)
        for name in ("Authentication-Results", "Received-SPF", "DKIM-Signature")
    )
    methods, signals = {}, []
    for method, observations in entries.items():
        results = sorted({result for _, result in observations})
        sources = sorted({source for source, _ in observations})
        status = (
            "unavailable"
            if unavailable
            else "missing"
            if not results
            else "ambiguous"
            if len(results) > 1 or "unrecognized" in results
            else "declared"
        )
        methods[method] = {"status": status, "results": results, "sources": sources}
        if status == "ambiguous":
            signals.append(
                signal(
                    f"auth.{method}_ambiguous",
                    "authentication",
                    f"Nagłówki podają niejednoznaczne wyniki {method.upper()}.",
                    ", ".join(sources),
                    AUTH_LIMITATION,
                )
            )
        elif set(results) & {"fail", "softfail", "temperror", "permerror"}:
            signals.append(
                signal(
                    f"auth.{method}_declared_problem",
                    "authentication",
                    f"Zadeklarowano problem z {method.upper()}.",
                    ", ".join(sources),
                    AUTH_LIMITATION,
                )
            )
    result = {
        "status": "unavailable"
        if unavailable
        else "declared_headers_only"
        if has_header
        else "missing",
        "independent_verification": "not_performed",
        "methods": methods,
        "dkim_signature_present": None
        if unavailable
        else bool(headers.get("DKIM-Signature")),
        "unparsed_headers": unparsed,
        "limitations": AUTH_LIMITATION,
    }
    return result, signals
