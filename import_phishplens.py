import argparse
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from ai_email_security.artifacts import identifier, sha256_file, write_json, write_rows
from ai_email_security.config import project_path
from ai_email_security.eml_reader import InputError, read_eml
from ai_email_security.text_features import PREPROCESSING_VERSION, mail_text


RECORD_ID = "23579138"
PUBLISHER_URL = "https://doi.org/10.5281/zenodo.23579138"
RELEASE_VERSION = "1.0"
ARCHIVE_BYTES = 13_148_767
ARCHIVE_MD5 = "fb52a20ae6de88d8fd0487874977bfc3"
ARCHIVE_SHA256 = "0074fea6e653a280ba826e4a1b635687b96ec3bfd0d9294fe60e20a0d6e9f83e"
MAX_MEMBERS = 1000
MAX_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
SOURCES = ("university", "private", "crafted")
LANGUAGES = ("en", "pl")
LABELS = {"ham": 0, "phishing": 1, "spam": None}
PUBLISHED_COUNTS = {"university": 495, "private": 181, "crafted": 111}


def archive_members(archive):
    members = [item for item in archive.infolist() if not item.is_dir()]
    if (
        len(members) > MAX_MEMBERS
        or sum(item.file_size for item in members) > MAX_UNCOMPRESSED_BYTES
        or len({item.filename for item in members}) != len(members)
    ):
        raise ValueError("Invalid PhishPLENS archive size or member identities")
    emails = {source: {} for source in SOURCES}
    for member in members:
        path = PurePosixPath(member.filename)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in member.filename
            or len(path.parts) < 2
            or path.parts[0] not in emails
        ):
            raise ValueError("Unexpected archive member path")
        source = path.parts[0]
        if member.filename == f"{source}/labels_{source}.csv":
            continue
        if path.suffix.lower() != ".eml" or path.name in emails[source]:
            raise ValueError("Unexpected or duplicate EML member")
        emails[source][path.name] = member
    return emails


def distribution(counts):
    return [
        {
            "source": source,
            "language": language,
            "classification": label,
            "count": count,
        }
        for (source, language, label), count in sorted(counts.items())
    ]


def read_release(archive):
    emails = archive_members(archive)
    records, input_counts, retained, rejected = (
        defaultdict(list),
        Counter(),
        Counter(),
        Counter(),
    )
    for source in SOURCES:
        labels = pd.read_csv(
            BytesIO(archive.read(f"{source}/labels_{source}.csv")),
            sep=None,
            engine="python",
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
        required = ("file", "classification", "language")
        if not set(required) <= set(labels.columns):
            raise ValueError("Missing PhishPLENS annotation columns")
        seen = set()
        for filename, classification, language in labels[list(required)].itertuples(
            index=False, name=None
        ):
            name = PurePosixPath(filename.replace("\\", "/")).name
            if (
                name not in emails[source]
                or name in seen
                or classification not in LABELS
                or (source == "crafted" and classification != "ham")
                or not language
            ):
                raise ValueError("Inconsistent email annotation or source")
            seen.add(name)
            key = (source, language, classification)
            input_counts[key] += 1
            if language not in LANGUAGES:
                rejected[(*key, "language_out_of_scope")] += 1
                continue
            raw = archive.read(emails[source][name])
            try:
                mail = read_eml(raw, extract_attachment_text=False)
            except InputError as exc:
                rejected[(*key, str(exc))] += 1
                continue
            text = mail_text(mail)
            if not re.search(r"\w", text):
                rejected[(*key, "empty_text")] += 1
                continue
            crafted = source == "crafted"
            records[(source, language)].append(
                {
                    "id": hashlib.sha256(
                        f"{source}/{name}".encode("utf-8")
                    ).hexdigest(),
                    "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "source": f"phishplens-{source}",
                    "language": language,
                    "classification": classification,
                    "label": LABELS[classification],
                    "data_origin": "synthetic" if crafted else "real",
                    "generation_method": "human_authored_controlled" if crafted else "",
                    "text": text,
                }
            )
            retained[key] += 1
        if seen != emails[source].keys():
            raise ValueError("Unannotated EML members in the release")
    return records, {
        "actual_counts_by_source": {source: len(emails[source]) for source in SOURCES},
        "input_distribution": distribution(input_counts),
        "parsed_distribution": distribution(retained),
        "rejections": [
            {
                "source": source,
                "language": language,
                "classification": label,
                "reason": reason,
                "count": count,
            }
            for (source, language, label, reason), count in sorted(rejected.items())
        ],
    }


def source_spec(source, language, filename, digest, retrieved_at):
    return {
        "id": f"phishplens-{source}-{language}",
        "source": f"phishplens-{source}",
        "path": filename,
        "sha256": digest,
        "role": "development",
        "publisher_url": PUBLISHER_URL,
        "version": RELEASE_VERSION,
        "retrieved_at": retrieved_at,
        "license": "CC BY 4.0",
        "research_allowed": True,
        "origin": f"Publisher-declared collected {source} mail, pseudonymized",
        "label_definition": "Publisher ham=0, phishing=1; spam excluded from binary labels",
        "language": language,
        "synthetic": False,
        "review_status": "pending",
        "review_reason": "Archive and annotations verified. Published counts differ from the actual release; role provisional for audit, not approved for training.",
    }


def import_release(path):
    path = Path(path).resolve()
    if path.stat().st_size != ARCHIVE_BYTES or sha256_file(path) != ARCHIVE_SHA256:
        raise ValueError("Archive does not match the reviewed PhishPLENS release")
    with ZipFile(path) as archive:
        records, audit = read_release(archive)
    output = project_path("data") / "candidates" / RECORD_ID / "imports" / identifier()
    output.mkdir(parents=True, exist_ok=False)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    specs, files = [], []
    for (source, language), rows in sorted(records.items()):
        target = output / f"{source}-{language}.jsonl"
        write_rows(target, rows)
        digest = sha256_file(target)
        files.append({"path": target.name, "sha256": digest, "rows": len(rows)})
        if source != "crafted":
            specs.append(
                source_spec(source, language, target.name, digest, retrieved_at)
            )
    for profile, languages in (
        ("en", ("en",)),
        ("pl", ("pl",)),
        ("bilingual", LANGUAGES),
    ):
        write_json(
            output / f"candidates-real-{profile}.json",
            {
                "status": "audit_only",
                "sources": [spec for spec in specs if spec["language"] in languages],
            },
        )
    write_json(
        output / "import-audit.json",
        {
            "status": "imported_not_approved",
            "publisher_url": PUBLISHER_URL,
            "version": RELEASE_VERSION,
            "license": "CC BY 4.0",
            "creators": [
                "Aleksandra Rząca",
                "Wojciech Matuszyński",
                "Łukasz Faber",
                "Kamil Faber",
            ],
            "retrieved_at": retrieved_at,
            "archive_bytes": ARCHIVE_BYTES,
            "publisher_md5": ARCHIVE_MD5,
            "archive_sha256": ARCHIVE_SHA256,
            "published_counts_by_source": PUBLISHED_COUNTS,
            "preprocessing": PREPROCESSING_VERSION,
            "attachment_extraction": False,
            "campaign_identifiers": "not_provided",
            "files": files,
            **audit,
        },
    )
    print("Imported candidate:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Import audited PhishPLENS data without training"
    )
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    import_release(args.archive)
