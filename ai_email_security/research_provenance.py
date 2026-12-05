import re


LANGUAGES = {"en", "pl", "mixed", "other", "unknown"}
DATA_ORIGINS = {"real", "synthetic", "unknown"}
PUBLIC_FIELDS = (
    "source",
    "category",
    "campaign",
    "template_id",
    "generator",
    "generation_method",
)
PUBLIC_LABEL_CHARS = 200
GENERATION_METHODS = {
    "ai_generated": "ai_generated",
    "llm_generated": "ai_generated",
    "generative_ai": "ai_generated",
    "ai_modified": "ai_modified",
    "llm_modified": "ai_modified",
    "ai_rephrased": "ai_modified",
    "llm_rephrased": "ai_modified",
    "template": "non_ai_synthetic",
    "template_generated": "non_ai_synthetic",
    "rule_based": "non_ai_synthetic",
    "manual": "non_ai_synthetic",
}
QWEN_LABEL = re.compile(
    r"(?<![a-z0-9])qwen(?:[0-9][a-z0-9.]*)?(?=$|[^a-z0-9])", re.IGNORECASE
)


def public_label(value, *, required=False):
    if value is None or value == "":
        if required:
            raise ValueError("A public identifier is required")
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > PUBLIC_LABEL_CHARS
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError(
            "Research identifiers must be short public labels, not message content"
        )
    return value


def generation_group(origin, method):
    if origin == "real":
        return "not_generated"
    if origin != "synthetic" or not method:
        return "unknown"
    normalized = re.sub(r"[\s-]+", "_", method.strip().lower())
    return GENERATION_METHODS.get(normalized, "unknown")


def case_provenance(case, *, approved=False):
    fields = {key: public_label(case.get(key)) for key in PUBLIC_FIELDS}
    language = case.get("language")
    origin = case.get("data_origin")
    origin = "unknown" if origin is None or origin == "" else origin
    if language is not None and (
        not isinstance(language, str) or language not in LANGUAGES
    ):
        raise ValueError("Invalid declared research language")
    if not isinstance(origin, str) or origin not in DATA_ORIGINS:
        raise ValueError("Invalid declared data origin")
    if origin == "real" and (fields["generator"] or fields["generation_method"]):
        raise ValueError(
            "Generated examples must not be declared as real corpus examples"
        )
    return {
        "id": public_label(case.get("id"), required=True),
        "label": case["label"],
        **fields,
        "data_origin": origin,
        "ai_generation": generation_group(origin, fields["generation_method"]),
        "qwen_generator_reported": any(
            QWEN_LABEL.search(label) is not None
            for label in (fields["generator"], fields["generation_method"])
            if label
        ),
        "provenance_status": "approved_corpus" if approved else "operator_declared",
        "language_declared": language,
        "language_detected": None,
        "language": language if language in LANGUAGES else "unknown",
        "language_basis": "verified_corpus_metadata"
        if approved and language
        else "declared"
        if language
        else "unknown",
    }


def note_language(row, detection):
    detection = detection or {}
    detected = detection.get("code")
    if detected not in LANGUAGES:
        return
    row["language_detected"] = detected
    if (
        row["language_declared"] in (None, "unknown")
        and detection.get("status") != "unavailable"
    ):
        row["language"] = detected
        row["language_basis"] = "detected" if detected != "unknown" else "unknown"
