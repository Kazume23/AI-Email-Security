import ipaddress
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from urllib.parse import parse_qsl, urlsplit

import idna

from .config import SETTINGS
from .signals import signal

HTTP_URL = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
URL_LIMITATION = "Sygnał strukturalny; nie odwiedzono adresu ani nie potwierdzono złośliwej zawartości."


def discover_http_urls(text):
    return [match.group().rstrip(".,;") for match in HTTP_URL.finditer(text)]


def normalize_host(host):
    if not host:
        return None
    host = host.rstrip(".")
    try:
        return str(ipaddress.ip_address(host)), True
    except ValueError:
        pass
    try:
        return idna.encode(host, uts46=True, std3_rules=True).decode(
            "ascii"
        ).casefold(), False
    except (idna.IDNAError, UnicodeError):
        return None


def parse_address(url):
    if any(character.isspace() or ord(character) < 32 for character in url):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme.casefold() not in ("http", "https") or not parsed.hostname:
            return None
        if parsed.port == 0:
            return None
        host = normalize_host(parsed.hostname)
        return (parsed, *host) if host else None
    except ValueError:
        return None


def visible_hostname(text):
    text = text.strip()
    links = discover_http_urls(text)
    if len(links) == 1:
        address = links[0]
    elif re.fullmatch(r"[^\s/:@]+(?:\.[^\s/:@]+)+", text):
        address = "https://" + text
    else:
        return None
    parsed = parse_address(address)
    return parsed[1] if parsed else None


@lru_cache(maxsize=1)
def suffix_extractor():
    from tldextract import TLDExtract

    return TLDExtract(
        suffix_list_urls=(),
        cache_dir=None,
        fallback_to_snapshot=True,
        include_psl_private_domains=True,
    )


def host_domains(host, is_ip=False):
    if is_ip:
        return None, None
    try:
        extracted = suffix_extractor()(host)
        registered = extracted.top_domain_under_public_suffix
        return (registered, extracted.subdomain or None) if registered else (None, None)
    except (ImportError, OSError, ValueError, RuntimeError):
        return None, None


def mixed_scripts(host):
    try:
        decoded = idna.decode(host)
    except (idna.IDNAError, UnicodeError):
        return False
    for label in decoded.split("."):
        scripts = {
            unicodedata.name(character, "").split(" ", 1)[0]
            for character in label
            if character.isalpha()
        }
        if len(scripts & {"LATIN", "CYRILLIC", "GREEK"}) > 1:
            return True
    return False


def classify_query(query, max_fields):
    try:
        values = parse_qsl(query, max_num_fields=max_fields)
    except ValueError:
        return "limit"
    return (
        "nested_url"
        if any(parse_address(value) is not None for _, value in values)
        else "no_nested_url_detected"
    )


def inspect_url(url, index, visible_hosts):
    options = SETTINGS["urls"]
    observed = {
        "index": index,
        "status": "invalid",
        "scheme": None,
        "host": None,
        "registered_domain": None,
        "subdomain": None,
        "length_chars": len(url),
        "visible_hosts": sorted(visible_hosts),
        "contains_credentials": None,
    }
    source = f"link[{index}]"
    findings = []

    def note(identifier, description):
        findings.append(signal(identifier, "url", description, source, URL_LIMITATION))

    if len(url) > options["long_chars"]:
        note("url.long", "Odnośnik ma nietypowo długi adres.")
    parsed = parse_address(url)
    if parsed is None:
        try:
            scheme = urlsplit(url).scheme.lower()
        except ValueError:
            scheme = ""
        if scheme and scheme not in ("http", "https"):
            observed.update(status="unsupported_scheme", scheme=scheme[:32])
            if scheme in ("javascript", "data", "file"):
                note(
                    "url.non_web_scheme",
                    "Odnośnik używa protokołu spoza zwykłych adresów WWW; nie został otwarty.",
                )
        elif not scheme:
            observed.update(status="relative_or_unrecognized")
        else:
            note("url.invalid", "Nie można jednoznacznie odczytać adresu HTTP(S).")
        return observed, findings
    parts, host, is_ip = parsed
    registered, subdomain = host_domains(host, is_ip)
    has_credentials = parts.username is not None or parts.password is not None
    observed.update(
        status="parsed",
        scheme=parts.scheme.lower(),
        host=host,
        registered_domain=registered,
        subdomain=subdomain,
        contains_credentials=has_credentials,
    )
    if is_ip:
        note("url.ip_host", "Adres używa IP zamiast nazwy domeny.")
    if has_credentials:
        note(
            "url.userinfo",
            "Adres zawiera pole danych uwierzytelniających; nie pokazujemy jego wartości.",
        )
    if any(label.startswith("xn--") for label in host.split(".")):
        note("url.idn", "Domena zawiera międzynarodowe znaki (IDN/Punycode).")
        if mixed_scripts(host):
            note(
                "url.mixed_scripts",
                "W etykiecie domeny wykryto znaki z różnych alfabetów.",
            )
    if (
        re.search(r"%(?![\da-fA-F]{2})", url)
        or len(re.findall(r"%[\da-fA-F]{2}", url)) >= options["encoded_segments"]
    ):
        note(
            "url.encoding",
            "Adres zawiera liczne lub nieprawidłowe sekwencje kodowania procentowego.",
        )
    query = classify_query(parts.query, options["query_fields"])
    if query == "nested_url":
        note(
            "url.nested_destination",
            "Parametr adresu zawiera inny adres HTTP(S); nie zweryfikowano przekierowania.",
        )
    elif query == "limit":
        note(
            "url.query_limit",
            "Liczba parametrów przekracza limit lokalnego sprawdzania.",
        )
    for visible in visible_hosts:
        visible_domain, _ = host_domains(visible)
        if (visible_domain or visible) != (registered or host):
            note(
                "url.visible_target_mismatch",
                "Domena widocznego tekstu odnośnika różni się od domeny jego celu.",
            )
            break
    return observed, findings


def inspect_urls(mail):
    labels = defaultdict(set)
    for anchor in mail.get("link_labels", []):
        labels[anchor["target"]].add(anchor["visible_host"])
    items, signals = [], []
    for index, url in enumerate(mail.get("links", []), start=1):
        item, findings = inspect_url(url, index, labels[url])
        items.append(item)
        signals.extend(findings)
    return {
        "status": "local_only",
        "count": len(items),
        "items": items,
        "limitations": URL_LIMITATION,
    }, signals
