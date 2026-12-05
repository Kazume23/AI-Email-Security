import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ai_email_security.artifacts import identifier, sha256_file, write_json, write_rows
from ai_email_security.config import SETTINGS, project_path
from ai_email_security.text_features import PREPROCESSING_VERSION, prepare_text
from prepare_data import text_digest


PANZA_VERSION = "3c972a7d1e8f747eedb5351003f4adb0cf35ffe7"
PANZA_URL = "https://huggingface.co/datasets/ISTA-DASLab/Panza-emails"
PANZA_FILES = {
    "david/train.jsonl": "2751bc1f6e10f51b0c941470bba7fa92d9f73fbf45200a238f200286b9351ce0",
    "david/test.jsonl": "ab83aa75e39b4a17dcf1414056401d4ebb6a3f702f4af7cbe2956c87dc492a7e",
    "isabel/train.jsonl": "29de1484901eb530609522da469a66caf78fc339655478d84eb7cb0a1e2a316b",
    "isabel/test.jsonl": "c01dfbda282d4b66a6f171f9b415a11dfed5f1468bb67eef85df37bf4ad3c74c",
    "marcus/train.jsonl": "cf15353ac9809778dd39044639f0c10b8ac256a0b29557d88f92c261b946e227",
    "marcus/test.jsonl": "a30de02579e2a5cff4ada67a1e05d4671eef152ce81338813b0135d838ce1b0a",
}
MEAJOR_URL = "https://doi.org/10.5281/zenodo.18471483"
MEAJOR_SHA256 = "5a9de6c207634f068928ed0cc68d78ee2fd594ed9a587daf4048974c95715c1a"
MEAJOR_SOURCES = ("trec5", "trec6", "trec7")
MEAJOR_LIMIT_PER_SOURCE = 1000
SFT_URL = "https://huggingface.co/datasets/shefowl/polish-sft-synthetic"
SFT_VERSION = "6b1e1c13e6041bbeb34f4a48e091696b37cd837f"
SFT_SHA256 = "32c18e513f29b00e87e4b9d5524d43cb988744715435163cd357d681bcfb11b6"
SFT_GENERATOR = "DeepSeek V4.1 Flash 1017"
MIN_TEXT_CHARS = 20
SFT_EMAIL_MARKER = re.compile(
    r"\b(?:temat|szanown\w*|dzień dobry|witam|z poważaniem|pozdrawiam)\b",
    re.IGNORECASE,
)


def verified_rows(path, expected, *, joined_lines=None):
    if sha256_file(path) != expected:
        raise ValueError(f"Source checksum mismatch: {path.name}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                rows = (json.loads(line),)
            except json.JSONDecodeError:
                if joined_lines is None:
                    raise
                first, offset = json.JSONDecoder().raw_decode(line.lstrip())
                rows = (first, json.loads(line.lstrip()[offset:]))
                joined_lines["recovered_joined_jsonl_lines"] += 1
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Invalid source record")
                yield row


def clean_text(subject, body):
    if not isinstance(subject, str) or not isinstance(body, str):
        return None
    text = prepare_text(subject, body)
    if (
        MIN_TEXT_CHARS <= len(text) <= SETTINGS["limits"]["text_chars"]
        and re.search(r"\w", text)
        and re.search(r"\w", body)
    ):
        return text
    return None


def benign_record(text, record_id, language="en", **extra):
    return {
        "id": record_id,
        "text": text,
        "label": 0,
        "language": language,
        **extra,
    }


def read_panza(folder):
    records, input_counts, repairs = defaultdict(list), Counter(), Counter()
    for filename, checksum in sorted(PANZA_FILES.items()):
        donor = filename.split("/")[0]
        for index, row in enumerate(
            verified_rows(folder / filename, checksum, joined_lines=repairs)
        ):
            input_counts[donor] += 1
            text = clean_text(row.get("subject"), row.get("email"))
            if text is not None:
                records[f"panza-{donor}"].append(
                    benign_record(text, f"{filename}:{index}")
                )
    return records, {
        "input_by_donor": dict(input_counts),
        "recovered_joined_jsonl_lines": repairs["recovered_joined_jsonl_lines"],
    }


def select_meajor(frame, limit=MEAJOR_LIMIT_PER_SOURCE):
    columns = ["source", "language", "label", "subject", "body"]
    if not set(columns) <= set(frame.columns) or limit < 1:
        raise ValueError("Invalid MeAJOR schema or sample limit")
    candidates, uncertain = [], set()
    counts = Counter()
    for source, language, label, subject, body in (
        frame[columns]
        .fillna({"source": "", "language": "", "subject": "", "body": ""})
        .itertuples(index=False, name=None)
    ):
        if source not in MEAJOR_SOURCES:
            continue
        if label == 0 and language != "en":
            continue
        if label == 0:
            counts["declared_english_ham"] += 1
        text = clean_text(subject, body)
        if text is None:
            continue
        digest = text_digest(text)
        if label != 0:
            uncertain.add(digest)
        else:
            candidates.append((source, digest, text))
    records, seen = defaultdict(list), set()
    for source, digest, text in sorted(candidates):
        if digest in uncertain:
            counts["conflicting_ham_rows"] += 1
            continue
        if digest in seen:
            counts["duplicate_ham_rows"] += 1
            continue
        seen.add(digest)
        name = f"meajor-{source}"
        if len(records[name]) < limit:
            records[name].append(benign_record(text, digest))
    return records, {
        "input_rows": len(frame),
        "usable_english_ham_rows_before_deduplication": len(candidates),
        "distinct_unconflicted_english_ham": len(seen),
        "limit_per_source": limit,
        **dict(counts),
    }


def select_polish(rows):
    records, counts, seen = [], Counter(), set()
    for row in rows:
        counts["input_rows"] += 1
        if row.get("category") != "email_formal":
            continue
        counts["formal_email_rows"] += 1
        judge = row.get("judge", {})
        messages = row.get("messages", [])
        if (
            not isinstance(judge, dict)
            or judge.get("fluency", 0) < 4
            or judge.get("task", 0) < 4
            or judge.get("loop") is not False
            or not isinstance(messages, list)
            or len(messages) != 2
            or not all(isinstance(message, dict) for message in messages)
            or [message.get("role") for message in messages] != ["user", "assistant"]
        ):
            continue
        prompt, answer = (message.get("content") for message in messages)
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        text = clean_text("", answer)
        if text is None or not SFT_EMAIL_MARKER.search(text):
            continue
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ValueError("Invalid or repeated Polish SFT record ID")
        seen.add(record_id)
        records.append(
            benign_record(
                text,
                record_id,
                "pl",
                template_id="polish-sft:" + text_digest(prepare_text("", prompt)),
                generation_method="llm_generated_formal_email",
                generator=SFT_GENERATOR,
                topic=row.get("domain", ""),
            )
        )
    return {"polish-sft-formal": records}, dict(counts)


def source_entry(source, path, retrieved_at):
    synthetic = source == "polish-sft-formal"
    if source.startswith("panza-"):
        url, version, license_id = PANZA_URL, PANZA_VERSION, "Apache-2.0"
        origin = "Pseudonymized, consented donor-authored English correspondence"
        definition = "Presumed benign donor-authored mail; not threat-adjudicated"
    elif source.startswith("meajor-"):
        url, version, license_id = MEAJOR_URL, "2.0", "CC BY 4.0"
        origin = "Anonymized genuine TREC email, publisher label 0 only"
        definition = "Publisher benign/ham label only; ambiguous spam is never phishing"
    elif synthetic:
        url, version, license_id = SFT_URL, SFT_VERSION, "CC BY 4.0"
        origin = (
            "Public synthetic Polish formal correspondence, language-judge filtered"
        )
        definition = "Presumed benign synthetic writing exercises, not real emails"
    else:
        raise ValueError("Unknown supplemental source")
    return {
        "id": source,
        "source": source,
        "path": path.name,
        "sha256": sha256_file(path),
        "role": "development",
        "training_only": True,
        "publisher_url": url,
        "version": version,
        "license": license_id,
        "retrieved_at": retrieved_at,
        "research_allowed": True,
        "origin": origin,
        "label_definition": definition,
        "language": "pl" if synthetic else "en",
        "synthetic": synthetic,
        "review_status": "development_only",
        "review_reason": "Supplemental negative class; not an independent research benchmark",
    }


def import_sources(panza, meajor, polish):
    if sha256_file(meajor) != MEAJOR_SHA256:
        raise ValueError("MeAJOR release checksum mismatch")
    panza_records, panza_audit = read_panza(panza)
    meajor_records, meajor_audit = select_meajor(
        pd.read_parquet(
            meajor, columns=["source", "language", "label", "subject", "body"]
        )
    )
    polish_records, polish_audit = select_polish(verified_rows(polish, SFT_SHA256))
    output = (
        project_path("data")
        / "candidates"
        / "benign-supplement"
        / "imports"
        / identifier()
    )
    output.mkdir(parents=True, exist_ok=False)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    specs, files = [], []
    for source, rows in sorted(
        {**panza_records, **meajor_records, **polish_records}.items()
    ):
        if not rows:
            continue
        path = output / f"{source}.jsonl"
        write_rows(path, rows)
        spec = source_entry(source, path, retrieved_at)
        specs.append(spec)
        files.append({"path": path.name, "sha256": spec["sha256"], "rows": len(rows)})
    if not specs:
        raise ValueError("No valid supplemental records")
    write_json(
        output / "candidates.json", {"status": "development_only", "sources": specs}
    )
    write_json(
        output / "import-audit.json",
        {
            "status": "development_only",
            "preprocessing": PREPROCESSING_VERSION,
            "retrieved_at": retrieved_at,
            "panza": {
                "revision": PANZA_VERSION,
                "release_sha256": PANZA_FILES,
                **panza_audit,
            },
            "meajor": {"release_sha256": MEAJOR_SHA256, **meajor_audit},
            "polish_sft": {
                "revision": SFT_VERSION,
                "release_sha256": SFT_SHA256,
                **polish_audit,
            },
            "files": files,
        },
    )
    print("Imported supplemental data:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Import verified supplemental benign email sources"
    )
    parser.add_argument("--panza", required=True, type=Path)
    parser.add_argument("--meajor", required=True, type=Path)
    parser.add_argument("--polish-sft", required=True, type=Path)
    args = parser.parse_args()
    import_sources(args.panza, args.meajor, args.polish_sft)
