from .config import SETTINGS


PROFILE_SCHEMA = "classifier-corpus-v1"
PROVENANCE_FIELDS = (
    "language",
    "data_origin",
    "template_id",
    "generator",
    "generation_method",
)


def profile_policy(name):
    if name not in SETTINGS["corpus_profiles"]:
        raise ValueError("Unknown additional corpus profile")
    experiment = SETTINGS["experiment"]
    return {
        **SETTINGS["corpus_profiles"][name],
        "min_train_groups_per_class_language": experiment["min_train_groups_per_class"],
        "min_evaluation_groups_per_class_language": experiment[
            "min_evaluation_groups_per_class"
        ],
        "partition_ratios": [0.7, 0.15, 0.15],
        "seed": SETTINGS["training"]["seed"],
    }


def profile_source_reviewed(spec, policy):
    from prepare_experiment import source_reviewed

    synthetic = policy["data_origin"] == "synthetic"
    languages = (*policy["languages"], "multilingual")
    method = spec.get("generation_method")
    return (
        source_reviewed(spec)
        and spec.get("language") in languages
        and spec.get("synthetic") is synthetic
        and (not synthetic or (isinstance(method, str) and bool(method.strip())))
    )


def add_provenance(records, frame, spec):
    declared = spec.get("language")
    if (
        declared not in ("en", "pl", "multilingual")
        or type(spec.get("synthetic")) is not bool
    ):
        raise ValueError("Explicit source language and real/synthetic origin required")
    if "language" in frame:
        languages = frame["language"].fillna("").astype(str).str.strip().str.lower()
        if not languages.isin(["en", "pl"]).all() or (
            declared != "multilingual" and not languages.eq(declared).all()
        ):
            raise ValueError(
                "Record language differs from the verified source metadata"
            )
        records["language"] = languages
    elif declared == "multilingual":
        raise ValueError(
            "Multilingual sources require a verified language for each record"
        )
    else:
        records["language"] = declared
    records["data_origin"] = "synthetic" if spec["synthetic"] else "real"
    for key in ("template_id", "generator", "generation_method"):
        records[key] = (
            frame[key].fillna("").astype(str).str.strip()
            if key in frame
            else str(spec.get(key) or "").strip()
        )
    if spec["synthetic"] and (
        records["template_id"].eq("").any() or records["generation_method"].eq("").any()
    ):
        raise ValueError(
            "Synthetic records require a documented generation method and template family"
        )
    if not spec["synthetic"] and (
        records["generation_method"].ne("").any() or records["generator"].ne("").any()
    ):
        raise ValueError("Generated records cannot be declared real")
