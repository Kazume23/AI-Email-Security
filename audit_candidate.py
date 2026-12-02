import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from ai_email_security.config import project_path
from ai_email_security.text_features import prepare_text
from build_corpus import template_groups
from prepare_experiment import sha256_file


def download_files(record, filenames):
    folder = project_path("data") / "candidates" / record
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://zenodo.org/api/records/{record}", timeout=60
    ) as response:
        metadata = json.load(response)
    files = {item["key"]: item for item in metadata["files"]}
    checksums = {}
    for filename in filenames:
        source = files[filename]
        path = folder / filename
        if not path.exists():
            temporary = path.with_suffix(".part")
            with (
                urllib.request.urlopen(
                    source["links"]["self"], timeout=120
                ) as response,
                temporary.open("wb") as stream,
            ):
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(path)
        algorithm, expected = source["checksum"].split(":")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual != expected:
            raise ValueError(f"Candidate checksum mismatch: {filename}")
        checksums[filename] = {
            "published": source["checksum"],
            "sha256": sha256_file(path),
        }
    info = {
        "record": record,
        "publisher_url": f"https://zenodo.org/records/{record}",
        "version": metadata["metadata"].get("version"),
        "license": metadata["metadata"].get("license"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "checksums": checksums,
    }
    return folder, info


def validation_v3():
    files = ("Phishing_validation_emails_v3.csv", "phishing_v3_metadata.csv")
    folder, info = download_files("23954793", files)
    data = pd.read_csv(folder / files[0])
    metadata = pd.read_csv(folder / files[1])
    if (
        len(data) != len(metadata)
        or not metadata["record_id"].is_unique
        or not data["Email Type"].eq(metadata["email_type"]).all()
    ):
        raise ValueError("Dataset and template metadata do not align")
    text = data["Email Text"].fillna("").map(lambda value: prepare_text("", value))
    declared = metadata["template_id"].where(
        metadata["source_category"].eq("generated_v3"), ""
    )
    groups, combined_groups = template_groups(text, declared, include_heuristic=True)
    breakdown = metadata.groupby(["source_category", "email_type"]).agg(
        rows=("record_id", "size"), templates=("template_id", "nunique")
    )
    report = {
        **info,
        "version": info["version"] or "v3",
        "rows": len(data),
        "classes": data["Email Type"].value_counts().to_dict(),
        "unique_texts": int(text.nunique()),
        "heuristic_groups": len(set(groups)),
        "groups_with_declared_templates": len(set(combined_groups)),
        "source_categories": [
            {
                "category": category,
                "label": label,
                "rows": int(row["rows"]),
                "templates": int(row["templates"]),
            }
            for (category, label), row in breakdown.iterrows()
        ],
        "metadata_columns": metadata.columns.tolist(),
        "metadata_rows": len(metadata),
        "declared_templates": int(metadata["template_id"].nunique())
        if "template_id" in metadata
        else None,
        "published_origin": "1900 synthetic variants, 100 real emails/SMS combined",
        "status": "rejected_for_research_training",
        "reason": "Fewer than 100 real messages per class across the corpus; published template dependence and mixed modality.",
    }
    for key in ("source", "origin", "is_synthetic", "synthetic", "label"):
        if key in metadata and metadata[key].nunique(dropna=False) <= 8:
            report[f"metadata_{key}_counts"] = {
                str(value): int(count)
                for value, count in metadata[key].value_counts(dropna=False).items()
            }
    (folder / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def audit():
    filename = "meajor_cleaned_preprocessed.parquet.gzip"
    folder, info = download_files("18471483", [filename])
    frame = pd.read_parquet(folder / filename)
    report = {
        **info,
        "rows": len(frame),
        "columns": list(frame.columns),
        "status": "candidate_only_not_approved_for_training",
    }
    for column in ("source", "label"):
        if column in frame:
            report[column] = {
                str(key): int(value)
                for key, value in frame[column].value_counts(dropna=False).items()
            }
    if {"source", "label"}.issubset(frame.columns):
        report["source_label"] = {
            str(key): int(value)
            for key, value in frame.groupby(["source", "label"]).size().items()
        }
    (folder / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=("meajor", "validation-v3"), default="meajor"
    )
    args = parser.parse_args()
    (audit if args.source == "meajor" else validation_v3)()
