import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ai_email_security.config import SETTINGS, project_path
from ai_email_security.text_features import PREPROCESSING_VERSION, prepare_text
from build_corpus import template_groups
from prepare_data import grouped_folds, text_digest


SCHEMA = "keras-corpus-v030"
SPLITS = ("train", "validation", "test", "independent")
FIELDS = (
    "text",
    "label",
    "group",
    "digest",
    "source",
    "campaign",
    "category",
    "origin",
)
HISTORICAL = ("history", "legacy_train")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_file(path, expected):
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return digest


def normalize(frame, source, origin, label_map=None):
    if "label" not in frame or not (
        "text" in frame or {"subject", "body"} <= set(frame.columns)
    ):
        raise ValueError("Records require label and text or subject/body")
    if "text" in frame:
        text = (
            frame["text"]
            .fillna("")
            .astype(str)
            .map(lambda value: prepare_text("", value))
        )
    else:
        text = [
            prepare_text(subject, body)
            for subject, body in zip(
                frame["subject"].fillna(""), frame["body"].fillna("")
            )
        ]
    labels = (
        frame["label"].map(label_map)
        if label_map
        else pd.to_numeric(frame["label"], errors="coerce")
    )
    labels = labels.where(labels.isin([0, 1]))
    result = pd.DataFrame(
        {"text": text, "label": labels, "source": source, "origin": origin}
    )
    for key in ("campaign", "category"):
        result[key] = frame[key].fillna("").astype(str) if key in frame else ""
    result["digest"] = result["text"].map(text_digest)
    return result


def historical_frames(folder):
    expected = SETTINGS["experiment"]
    baseline_path = project_path("models") / expected["baseline_id"]
    baseline = read_json(baseline_path / "metadata.json")
    if (
        baseline["model_id"] != expected["baseline_id"]
        or baseline["model_sha256"] != expected["baseline_sha256"]
    ):
        raise ValueError("Historical baseline does not match the protocol")
    verify_file(baseline_path / "model.keras", expected["baseline_sha256"])
    manifest = baseline["manifest"]
    raw_manifest = read_json(folder / "raw" / "source.json")
    hashes = {}
    frames = []
    for name in SETTINGS["dataset"]["files"]:
        path = folder / "raw" / name
        hashes[f"raw/{name}"] = verify_file(path, raw_manifest["checksums"][name])
        frame = pd.read_csv(path)
        frame["label"] = frame["label"].where(
            frame["label"] == (0 if name == "SpamAssasin.csv" else 1)
        )
        frames.append(normalize(frame, name, "history"))
    reviewed_path = folder / "reviewed.csv"
    hashes["reviewed.csv"] = verify_file(reviewed_path, manifest["source_sha256"])
    reviewed = pd.read_csv(reviewed_path)
    reviewed["campaign"] = "legacy:" + reviewed["group"].astype(str)
    reviewed = normalize(reviewed, reviewed["source"], "history")
    frames.append(reviewed)
    source_by_digest = reviewed.drop_duplicates("digest").set_index("digest")["source"]
    for name in ("train", "validation", "test"):
        path = folder / f"{name}.jsonl"
        hashes[path.name] = verify_file(path, manifest["splits"][name]["sha256"])
        frame = pd.read_json(path, lines=True, dtype={"group": str})
        frame["campaign"] = "legacy:" + frame["group"]
        records = normalize(
            frame, "legacy", "legacy_train" if name == "train" else "history"
        )
        records["source"] = records["digest"].map(source_by_digest).fillna("legacy")
        frames.append(records)
    return frames, hashes


def candidate_specs(path):
    if path is not None:
        specs = read_json(path)["sources"]
        if not isinstance(specs, list) or not specs:
            raise ValueError("Manifest requires a nonempty sources list")
        return specs, path.parent
    folder = project_path("data") / "v030"
    return [
        {
            "id": "zenodo13474746",
            "source": "zenodo13474746",
            "path": "external.csv",
            "role": "development",
            "review_status": "rejected",
            "sha256": read_json(folder / "source.json")["sha256"],
            "columns": {"Email Text": "text", "Email Type": "label"},
            "label_map": {"Safe Email": 0, "Phishing Email": 1},
        },
        {
            "id": "SunnyThakur25",
            "source": "SunnyThakur25",
            "path": "independent.jsonl",
            "role": "independent",
            "review_status": "rejected",
            "sha256": read_json(folder / "independent-source.json")["sha256"],
            "label_map": {"phishing": 1, "benign": 0},
        },
    ], folder


def source_reviewed(spec):
    required = (
        "publisher_url",
        "version",
        "license",
        "retrieved_at",
        "origin",
        "label_definition",
        "review_reason",
    )
    return (
        spec.get("review_status") == "accepted"
        and spec.get("research_allowed") is True
        and all(
            isinstance(spec.get(key), str) and spec[key].strip() for key in required
        )
    )


def is_reviewed(spec):
    return (
        source_reviewed(spec)
        and spec.get("language") == "en"
        and spec.get("synthetic") is False
    )


def load_candidates(specs, base, audit_only=False, *, enrich=None):
    frames, hashes, failures, seen = [], {}, {}, set()
    for spec in specs:
        identifier, source, role = (spec.get(key) for key in ("id", "source", "role"))
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Each source entry requires a unique ID")
        if (
            not isinstance(source, str)
            or not source
            or role not in ("development", "independent")
        ):
            raise ValueError("Invalid source or role")
        seen.add(identifier)
        path = base / spec["path"]
        try:
            actual = sha256_file(path)
        except OSError as exc:
            if not audit_only:
                raise
            failures[identifier] = {"reason": type(exc).__name__}
            continue
        if actual != spec["sha256"]:
            if not audit_only:
                raise ValueError(f"Checksum mismatch: {path.name}")
            failures[identifier] = {
                "reason": "checksum_mismatch",
                "expected_sha256": spec["sha256"],
                "actual_sha256": actual,
            }
            continue
        hashes[identifier] = actual
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        elif path.suffix.lower() == ".jsonl":
            frame = pd.read_json(path, lines=True)
        else:
            raise ValueError("Candidate must be a text CSV or JSONL")
        frame = frame.rename(columns=spec.get("columns", {}))
        records = normalize(frame, source, role, spec.get("label_map"))
        if enrich is not None:
            enrich(records, frame, spec)
        records["candidate"] = identifier
        frames.append(records)
    return frames, hashes, failures


def group_all(frames):
    combined = pd.concat(frames, ignore_index=True)
    combined["group"] = template_groups(combined["text"], combined["campaign"])
    return combined


def class_counts(frame):
    return {str(label): int((frame["label"] == label).sum()) for label in (0, 1)}


def group_counts(frame):
    return class_counts(frame.drop_duplicates(["group", "label"]))


def describe(frame):
    valid = frame[frame["label"].isin([0, 1])]
    table = valid.groupby(["source", "label"]).agg(
        messages=("digest", "nunique"), groups=("group", "nunique")
    )
    return {
        "rows": len(frame),
        "unique": int(frame["digest"].nunique()),
        "groups": int(frame["group"].nunique()),
        "classes": class_counts(valid),
        "groups_per_class": group_counts(valid),
        "unknown_label_rows": len(frame) - len(valid),
        "source_classes": [
            {
                "source": source,
                "label": int(label),
                "messages": int(row["messages"]),
                "groups": int(row["groups"]),
            }
            for (source, label), row in table.iterrows()
        ],
    }


def filter_groups(combined):
    history = combined[combined["origin"].isin(HISTORICAL)]
    historical_groups = set(history["group"])
    development_groups = set(combined.loc[combined["origin"] == "development", "group"])
    label_counts = combined.groupby("group")["label"].nunique()
    conflicts = set(label_counts[label_counts > 1].index)
    valid = combined[
        combined["label"].isin([0, 1])
        & combined["text"].str.len().between(1, SETTINGS["limits"]["text_chars"])
        & combined["text"].str.contains(r"\w", regex=True)
        & ~combined["group"].isin(conflicts)
    ].copy()
    valid["label"] = valid["label"].astype(int)
    legacy = valid[valid["origin"] == "legacy_train"].drop_duplicates("digest")
    development = valid[
        (valid["origin"] == "development") & ~valid["group"].isin(historical_groups)
    ].drop_duplicates("digest")
    independent = valid[
        (valid["origin"] == "independent")
        & ~valid["group"].isin(historical_groups | development_groups)
    ].drop_duplicates("digest")
    return (
        legacy,
        development,
        independent,
        {
            "conflicting_groups": len(conflicts),
            "historical_groups": len(historical_groups),
            "historical_overlap_rows": int(
                (
                    combined["origin"].isin(["development", "independent"])
                    & combined["group"].isin(historical_groups)
                ).sum()
            ),
            "development_independent_overlap_rows": int(
                (
                    (combined["origin"] == "independent")
                    & combined["group"].isin(development_groups)
                ).sum()
            ),
        },
    )


def require_groups(frame, minimum, name):
    counts = group_counts(frame)
    if min(counts.values()) < minimum:
        raise ValueError(
            f"{name}: require {minimum} independent groups per class, have {counts}"
        )


def require_mixed_source(frame, name, minimum):
    mixed = frame.groupby("source")["label"].nunique()
    mixed_rows = frame[frame["source"].isin(mixed[mixed == 2].index)]
    if min(group_counts(mixed_rows).values()) < minimum:
        raise ValueError(
            f"{name}: insufficient groups from sources containing both verified classes"
        )


def check_independence(independent, previous):
    seen_sources = set(previous["source"])
    shared = independent[independent["source"].isin(seen_sources)]
    if not shared.empty:
        previous = previous[previous["source"].isin(shared["source"])]
        if shared["campaign"].eq("").any() or previous["campaign"].eq("").any():
            raise ValueError(
                "Independent source overlaps without complete campaign identifiers"
            )
        if set(shared["campaign"]) & set(previous["campaign"]):
            raise ValueError("Independent campaign overlaps with previous data")


def assert_disjoint(parts):
    keys = pd.concat(
        [
            frame[["group", "digest"]].assign(split=name)
            for name, frame in parts.items()
        ],
        ignore_index=True,
    )
    for column in ("group", "digest"):
        if (keys.groupby(column)["split"].nunique() > 1).any():
            raise ValueError(f"Leakage between final splits: {column}")
    if keys["digest"].duplicated().any():
        raise ValueError("Duplicate digest in final splits")


def partition_development(development, independent, seed, strata=None):
    folds = grouped_folds(development, 20, seed, strata=strata)
    return {
        "train": development[folds < 14],
        "validation": development[folds.between(14, 16)],
        "test": development[folds >= 17],
        "independent": independent,
    }


def split_corpus(legacy, development, independent, previous, policy):
    require_groups(
        development,
        policy["min_train_groups_per_class"]
        + 2 * policy["min_evaluation_groups_per_class"],
        "development",
    )
    require_groups(
        independent, policy["min_evaluation_groups_per_class"], "independent"
    )
    check_independence(independent, previous)
    require_mixed_source(
        development, "development", policy["min_train_groups_per_class"]
    )
    require_mixed_source(
        independent, "independent", policy["min_evaluation_groups_per_class"]
    )
    parts = partition_development(
        development, independent, SETTINGS["training"]["seed"]
    )
    new_train = parts["train"]
    parts["train"] = pd.concat([legacy, new_train], ignore_index=True)
    require_groups(new_train, policy["min_train_groups_per_class"], "new training")
    require_mixed_source(
        new_train, "new training", policy["min_train_groups_per_class"]
    )
    for name in SPLITS[1:]:
        require_groups(parts[name], policy["min_evaluation_groups_per_class"], name)
        require_mixed_source(
            parts[name], name, policy["min_evaluation_groups_per_class"]
        )
    assert_disjoint(parts)
    return parts


def approved_manifest(folder):
    manifest = read_json(folder / "manifest.json")
    if (
        manifest.get("schema_version") != SCHEMA
        or manifest.get("status") != "approved"
        or not manifest.get("sources")
        or not all(is_reviewed(spec) for spec in manifest["sources"])
        or manifest.get("preprocessing") != PREPROCESSING_VERSION
        or manifest.get("policy") != SETTINGS["experiment"]
        or manifest.get("grouping") != grouping_policy()
    ):
        raise ValueError(
            "Dataset is not approved under the current experiment protocol"
        )
    if set(manifest["splits"]) != set(SPLITS):
        raise ValueError("Incomplete approved dataset")
    verify_file(folder / "audit.json", manifest["audit_sha256"])
    audit = read_json(folder / "audit.json")
    if (
        audit["status"] != "approved"
        or audit["historical_hashes"] != manifest["historical_hashes"]
        or audit["candidate_hashes"] != manifest["candidate_hashes"]
        or audit.get("candidate_errors")
    ):
        raise ValueError("Corpus audit is not approved")
    for name in SPLITS:
        minimum = SETTINGS["experiment"][
            "min_train_groups_per_class"
            if name == "train"
            else "min_evaluation_groups_per_class"
        ]
        counts = manifest["splits"][name]["groups_per_class"]
        if set(counts) != {"0", "1"} or min(counts.values()) < minimum:
            raise ValueError(f"Insufficient recorded groups in {name}")
    return manifest


def grouping_policy():
    return {
        "version": "template-components-v2",
        "features": SETTINGS["training"]["grouping_features"],
        "similarity": SETTINGS["training"]["grouping_similarity"],
        "seed": SETTINGS["training"]["seed"],
        "text_chars_limit": SETTINGS["limits"]["text_chars"],
    }


def verified_split(folder, manifest, name, fields=FIELDS):
    if name not in SPLITS:
        raise ValueError("Unknown corpus split")
    info = manifest["splits"][name]
    path = folder / f"{name}.jsonl"
    verify_file(path, info["sha256"])
    frame = pd.read_json(
        path, lines=True, dtype={key: str for key in fields if key != "label"}
    )
    if (
        len(frame) != info["rows"]
        or not set(fields) <= set(frame.columns)
        or set(frame["label"]) != {0, 1}
        or frame["group"].isna().any()
        or frame["digest"].duplicated().any()
        or frame["text"].isna().any()
        or frame["source"].isna().any()
        or frame["group"].eq("").any()
        or frame["source"].eq("").any()
        or not frame["text"]
        .str.len()
        .between(1, SETTINGS["limits"]["text_chars"])
        .all()
        or (frame.groupby("group")["label"].nunique() > 1).any()
    ):
        raise ValueError(f"Invalid verified split: {name}")
    if not frame["text"].map(text_digest).eq(frame["digest"]).all():
        raise ValueError(f"Invalid text digest: {name}")
    if (
        not frame["text"]
        .map(lambda text: prepare_text("", text))
        .eq(frame["text"])
        .all()
    ):
        raise ValueError(f"Unnormalized text: {name}")
    if group_counts(frame) != info["groups_per_class"]:
        raise ValueError(f"Group counts do not match manifest: {name}")
    frame[["campaign", "category"]] = frame[["campaign", "category"]].fillna("")
    return frame


def load_split(folder, manifest, name):
    frame = verified_split(folder, manifest, name)
    if name == "train":
        new = frame[frame["origin"] == "development"]
        require_groups(
            new, SETTINGS["experiment"]["min_train_groups_per_class"], "new training"
        )
        require_mixed_source(
            new, "new training", SETTINGS["experiment"]["min_train_groups_per_class"]
        )
    else:
        require_groups(
            frame, SETTINGS["experiment"]["min_evaluation_groups_per_class"], name
        )
        require_mixed_source(
            frame, name, SETTINGS["experiment"]["min_evaluation_groups_per_class"]
        )
    return frame.assign(language="en", data_origin="real")


def prepare(audit_only=True, candidate_manifest=None):
    folder = project_path("data")
    candidate_manifest = (
        Path(candidate_manifest).resolve() if candidate_manifest else None
    )
    specs, base = candidate_specs(candidate_manifest)
    historical, historical_hashes = historical_frames(folder)
    candidates, candidate_hashes, failures = load_candidates(
        specs, base, audit_only=audit_only
    )
    combined = group_all(historical + candidates)
    if "candidate" not in combined:
        combined["candidate"] = None
    legacy, development, independent, checks = filter_groups(combined)
    policy = dict(SETTINGS["experiment"])
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = folder / "v030" / "prepared" / run
    output.mkdir(parents=True, exist_ok=False)
    audit = {
        "status": "audit_only",
        "historical_hashes": historical_hashes,
        "candidate_hashes": candidate_hashes,
        "candidate_errors": failures,
        "policy": policy,
        "grouping": grouping_policy(),
        "candidates": {
            name: describe(frame)
            for name, frame in combined[combined["candidate"].notna()].groupby(
                "candidate"
            )
        },
        "legacy_retained": describe(legacy),
        "eligible_development": describe(development),
        "eligible_independent": describe(independent),
        **checks,
    }
    audit_path = output / "audit.json"
    manifest = None
    try:
        if not audit_only:
            if candidate_manifest is None or not all(
                is_reviewed(spec) for spec in specs
            ):
                raise ValueError(
                    "Source review required; rejected or synthetic candidates cannot be used"
                )
            parts = split_corpus(
                legacy,
                development,
                independent,
                combined[combined["origin"] != "independent"],
                policy,
            )
            manifest = {
                "schema_version": SCHEMA,
                "status": "approved",
                "preprocessing": PREPROCESSING_VERSION,
                "source_sha256": sha256_file(candidate_manifest),
                "historical_hashes": historical_hashes,
                "candidate_hashes": candidate_hashes,
                "sources": [
                    {key: value for key, value in spec.items() if key != "path"}
                    for spec in specs
                ],
                "policy": policy,
                "grouping": grouping_policy(),
                "splits": {},
            }
            for name, frame in parts.items():
                target = output / f"{name}.jsonl"
                frame[list(FIELDS)].to_json(
                    target, orient="records", lines=True, force_ascii=False
                )
                manifest["splits"][name] = {
                    **describe(frame),
                    "sha256": sha256_file(target),
                }
            audit["status"] = "approved"
    except ValueError as exc:
        audit.update(status="rejected", reason=str(exc))
        raise
    finally:
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("Audit:", audit_path)
    if manifest is not None:
        manifest["audit_sha256"] = sha256_file(audit_path)
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit public email corpora before research training"
    )
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    prepare(audit_only=not args.prepare, candidate_manifest=args.candidates)
