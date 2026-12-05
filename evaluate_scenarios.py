import argparse
import json
import subprocess
import sys
from time import perf_counter

import pandas as pd

from ai_email_security.config import ROOT, project_path
from ai_email_security.eml_reader import read_eml
from ai_email_security.experiments import read_manifest
from ai_email_security.keras_client import load_bundle
from ai_email_security.keras_evaluation import (
    collect_predictions,
    summarize_predictions,
)
from ai_email_security.model_layers import architecture_of
from ai_email_security.text_features import mail_text, prepare_text
from build_corpus import template_groups
from prepare_data import text_digest
from train_model import identifier, write_json, write_rows


def scenario_frame():
    samples = ROOT / "samples"
    cases = json.loads((samples / "scenarios.json").read_text(encoding="utf-8"))
    rows = [
        {
            "id": case["id"],
            "category": case["category"],
            "label": case["label"],
            "text": prepare_text(case["subject"], case["body"]),
        }
        for case in cases
    ]
    manifest = samples / "comparison.jsonl"
    for case in read_manifest(manifest):
        raw = (manifest.parent / case["path"]).read_bytes()
        rows.append(
            {
                "id": case["id"],
                "category": case.get("category"),
                "label": case["label"],
                "text": mail_text(read_eml(raw)),
            }
        )
    frame = pd.DataFrame(rows)
    frame["source"] = "project-synthetic"
    frame["digest"] = frame["text"].map(text_digest)
    frame["group"] = template_groups(frame["text"])
    return frame


def evaluate_scenarios(bundles):
    frame = scenario_frame()
    output = project_path("reports") / "keras-diagnostics" / identifier()
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for requested in bundles:
        started = perf_counter()
        model, metadata = load_bundle(requested)
        loaded = perf_counter() - started
        rows, timing = collect_predictions(
            model, frame, metadata["settings"]["batch_size"]
        )
        for row, case_id in zip(rows, frame["id"]):
            row["id"] = case_id
        summary = {
            "model_id": metadata["model_id"],
            "model_sha256": metadata["model_sha256"],
            "architecture": architecture_of(model),
            "dataset_kind": "demonstration",
            "thresholds": metadata["thresholds"],
            **summarize_predictions(
                rows, metadata["thresholds"], {**timing, "load_seconds": loaded}
            ),
        }
        summaries.append(summary)
        write_rows(output / f"{metadata['model_id']}.jsonl", rows)
        print(
            json.dumps(
                {
                    "model": metadata["model_id"],
                    "warnings": summary["warnings"],
                    "coverage": summary["coverage"],
                    "samples": [
                        {
                            key: row.get(key)
                            for key in (
                                "id",
                                "label",
                                "score",
                                "verdict",
                                "tokens_used",
                                "tokens_omitted",
                                "used_oov_count",
                            )
                        }
                        for row in rows
                        if row["id"] in ("demo-safe", "demo-attachment")
                    ],
                },
                indent=2,
            )
        )
    write_json(
        output / "summary.json", {"dataset_kind": "demonstration", "models": summaries}
    )
    print("Development diagnostics:", output)
    return output


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]])
        )
    parser = argparse.ArgumentParser(
        description="Diagnose existing project examples without fitting"
    )
    parser.add_argument("--bundle", action="append")
    args = parser.parse_args()
    evaluate_scenarios(args.bundle or [None])
