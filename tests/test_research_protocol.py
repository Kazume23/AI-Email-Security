import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ai_email_security.artifacts import sha256_file
from ai_email_security.ollama_client import MODEL
from ai_email_security.research_protocol import (
    freeze_comparison,
    run_prepared_experiment,
)
from tests.test_demo import VALID


CONFIG = [
    {
        "id": "qwen-text",
        "kind": "standalone",
        "engine": "qwen",
        "input_profile": "subject_body",
    }
]
CODE = {"commit": "test-commit", "branch": "keras", "dirty": False}
SNAPSHOT = {"digest": "a" * 64, "version": "test"}


def confirmed_qwen(mail, signals, *, diagnostics=None, technical=None):
    diagnostics["response_model"] = MODEL
    return VALID


def fixture_dataset(root):
    dataset = root / "dataset"
    dataset.mkdir()
    frames, splits = {}, {}
    for split in ("train", "validation", "test", "independent"):
        entries = []
        for label in (0, 1):
            text = f"Ordinary neutral note for {split} number {label}."
            entries.append(
                {
                    "text": text,
                    "label": label,
                    "digest": hashlib.sha256(text.encode()).hexdigest(),
                    "group": f"{split}-{label}",
                    "source": f"source-{split}",
                    "campaign": f"campaign-{split}-{label}",
                    "category": "fixture",
                    "language": "en",
                    "data_origin": "real",
                }
            )
        path = dataset / f"{split}.jsonl"
        path.write_text(
            "\n".join(json.dumps(item) for item in entries), encoding="utf-8"
        )
        frames[split] = pd.DataFrame(entries)
        splits[split] = {"rows": len(entries), "sha256": sha256_file(path)}
    manifest = {"schema_version": "keras-corpus-v030", "splits": splits}
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dataset, manifest, frames


class ResearchProtocolTests(unittest.TestCase):
    def test_unconfirmed_model_identity_invalidates_a_prepared_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest, frames = fixture_dataset(root)
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.research_protocol.approved_training_manifest",
                    return_value=manifest,
                ),
                patch(
                    "ai_email_security.research_protocol.load_training_split",
                    side_effect=lambda folder, info, split: frames[split],
                ),
                patch("ai_email_security.experiments.git_state", return_value=CODE),
                patch(
                    "ai_email_security.research_protocol.git_state", return_value=CODE
                ),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.research_protocol.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.analyzer.analyze_with_model", return_value=VALID
                ),
            ):
                output = run_prepared_experiment(dataset, "validation", 2, CONFIG)
                info = json.loads((output / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(info["status"], "invalidated")
                self.assertFalse(info["integrity_consistent"])
                with self.assertRaises(ValueError):
                    freeze_comparison(output, dataset, CONFIG)

    def test_full_validation_freeze_and_single_final_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest, frames = fixture_dataset(root)
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.research_protocol.approved_training_manifest",
                    return_value=manifest,
                ),
                patch(
                    "ai_email_security.research_protocol.load_training_split",
                    side_effect=lambda folder, info, split: frames[split],
                ) as load,
                patch("ai_email_security.experiments.git_state", return_value=CODE),
                patch(
                    "ai_email_security.research_protocol.git_state", return_value=CODE
                ),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.research_protocol.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.analyzer.analyze_with_model",
                    side_effect=confirmed_qwen,
                ),
            ):
                with self.assertRaises(ValueError):
                    run_prepared_experiment(dataset, "test", 2, CONFIG)
                load.assert_not_called()
                short = run_prepared_experiment(dataset, "validation", 1, CONFIG)
                with self.assertRaises(ValueError):
                    freeze_comparison(short, dataset, CONFIG)
                validation = run_prepared_experiment(dataset, "validation", 2, CONFIG)
                info = json.loads((validation / "run.json").read_text(encoding="utf-8"))
                self.assertTrue(info["integrity_consistent"])
                self.assertEqual(
                    info["input_representation"],
                    "normalized_corpus_text_no_original_headers",
                )
                freeze = freeze_comparison(validation, dataset, CONFIG)
                self.assertNotIn("test", [call.args[2] for call in load.call_args_list])
                with self.assertRaises(ValueError):
                    run_prepared_experiment(dataset, "test", 1, CONFIG, frozen=freeze)
                changed = [{**CONFIG[0], "input_profile": "existing_systems"}]
                with self.assertRaises(ValueError):
                    run_prepared_experiment(dataset, "test", 2, changed, frozen=freeze)
                output = run_prepared_experiment(
                    dataset, "test", 2, CONFIG, frozen=freeze
                )
                self.assertEqual(
                    [call.args[2] for call in load.call_args_list].count("test"), 1
                )
                with self.assertRaises(FileExistsError):
                    run_prepared_experiment(dataset, "test", 2, CONFIG, frozen=freeze)
                self.assertEqual(
                    [call.args[2] for call in load.call_args_list].count("test"), 1
                )
            result = json.loads((output / "run.json").read_text(encoding="utf-8"))
            first_case = json.loads(
                (output / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(first_case["provenance_status"], "approved_corpus")
            self.assertEqual(first_case["language_basis"], "verified_corpus_metadata")
            self.assertEqual(first_case["data_origin"], "real")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["validation_run_id"], validation.name)
            self.assertEqual(result["frozen_selection_sha256"], sha256_file(freeze))
            self.assertTrue((validation / "final-test.result.json").is_file())
            self.assertIn(
                "validation_quality", json.loads(freeze.read_text(encoding="utf-8"))
            )

    def test_validation_output_integrity_is_checked_before_final_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest, frames = fixture_dataset(root)
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.research_protocol.approved_training_manifest",
                    return_value=manifest,
                ),
                patch(
                    "ai_email_security.research_protocol.load_training_split",
                    side_effect=lambda folder, info, split: frames[split],
                ) as load,
                patch("ai_email_security.experiments.git_state", return_value=CODE),
                patch(
                    "ai_email_security.research_protocol.git_state", return_value=CODE
                ),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.research_protocol.ollama_snapshot",
                    return_value=SNAPSHOT,
                ),
                patch(
                    "ai_email_security.analyzer.analyze_with_model",
                    side_effect=confirmed_qwen,
                ),
            ):
                validation = run_prepared_experiment(dataset, "validation", 2, CONFIG)
                frozen = freeze_comparison(validation, dataset, CONFIG)
                (validation / "summary.json").write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    run_prepared_experiment(
                        dataset, "independent", 2, CONFIG, frozen=frozen
                    )
                self.assertNotIn(
                    "independent", [call.args[2] for call in load.call_args_list]
                )
                self.assertFalse((validation / "final-independent.json").exists())
