import re
from functools import lru_cache

from .config import SETTINGS

DETECTOR = "py3langid-0.4.0"
TARGET_LANGUAGES = ("en", "pl")


@lru_cache(maxsize=1)
def identifier():
    from py3langid.langid import LanguageIdentifier, MODEL_FILE

    return LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)


def classify_fragment(text, options):
    words = re.findall(r"[^\W\d_]+", text)
    if (
        len(words) < options["minimum_words"]
        or sum(map(len, words)) < options["minimum_letters"]
    ):
        return None
    code, score = identifier().classify(text)
    return (
        code
        if code not in ("und", "zxx") and score >= options["minimum_confidence"]
        else None
    )


def detect_language(subject, body):
    options = SETTINGS["language"]
    text = re.sub(r"https?://\S+|\S+@\S+", " ", f"{subject}\n{body}")
    try:
        main = classify_fragment(text, options)
        segments = re.split(r"[\n.!?]+", text, maxsplit=options["segment_limit"] - 1)
        detected = {
            code
            for part in segments
            if (code := classify_fragment(part, options)) is not None
        }
    except (ImportError, OSError, ValueError, RuntimeError):
        return {
            "code": "unknown",
            "detector": DETECTOR,
            "status": "unavailable",
            "detected": [],
        }
    if main:
        detected.add(main)
    code = "unknown"
    if len(detected) > 1:
        code = "mixed"
    elif main:
        code = main if main in TARGET_LANGUAGES else "other"
    return {
        "code": code,
        "detector": DETECTOR,
        "status": "estimated",
        "detected": sorted(detected),
    }
