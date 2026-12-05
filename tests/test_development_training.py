import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ai_email_security.config import SETTINGS
from evaluate_model import evaluate_historical
from prepare_data import text_digest
from prepare_development import DEVELOPMENT_PROFILE, DEVELOPMENT_SCHEMA
from train_model import run_profile_training
from train_xgboost import run_training as train_xgboost


def fixture(texts, labels):
    digests = list(map(text_digest, texts))
    return pd.DataFrame(
        {
            "text": texts,
            "label": labels,
            "digest": digests,
            "group": digests,
            "source": "technical_fixture",
            "category": "toy",
            "language": "en",
            "data_origin": "fixture",
            "campaign": "",
            "template_id": "",
        }
    )


def parts_and_manifest():
    parts = {
        "train": fixture(
            [
                "blue circle",
                "orange square",
                "blue paper",
                "orange paper",
                "blue shape",
                "orange shape",
            ],
            [0, 1, 0, 1, 0, 1],
        ),
        "validation": fixture(["blue circle drawing", "orange square drawing"], [0, 1]),
    }
    manifest = {
        "schema_version": DEVELOPMENT_SCHEMA,
        "status": "development_only",
        "profile": DEVELOPMENT_PROFILE,
        "policy": {"languages": ["en", "pl"], "data_origin": "mixed"},
        "source_sha256": "fixture",
        "splits": {"train": {"sha256": "technical"}},
    }
    return parts, manifest


class DevelopmentTrainingTests(unittest.TestCase):
    def test_keras_development_training_does_not_freeze_final_test(self):
        parts, manifest = parts_and_manifest()
        settings = {
            **SETTINGS["training"],
            "max_tokens": 30,
            "embedding_dim": 4,
            "hidden_units": 4,
            "conv_filters": 4,
            "batch_size": 2,
            "epochs": 1,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            models = root / "models"
            models.mkdir()
            pointer = models / "current.json"
            pointer.write_text('{"bundle":"previous"}', encoding="utf-8")
            original = pointer.read_bytes()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (
                patch.dict(SETTINGS, {"training": settings}),
                patch("train_model.development_manifest", return_value=manifest),
                patch(
                    "train_model.load_development_split",
                    side_effect=lambda folder, metadata, name: parts[name],
                ) as splits,
                patch("train_model.approved_profile_manifest") as approved,
                patch("train_model.project_path", side_effect=lambda key: root / key),
                patch(
                    "train_model.tf.config.threading.set_intra_op_parallelism_threads"
                ),
                patch(
                    "train_model.tf.config.threading.set_inter_op_parallelism_threads"
                ),
                patch(
                    "train_model.git_state",
                    return_value={
                        "commit": "fixture",
                        "dirty": False,
                        "diff_sha256": None,
                    },
                ),
            ):
                output = run_profile_training(
                    root, DEVELOPMENT_PROFILE, "conv1d", 42, development=True
                )
            approved.assert_not_called()
            self.assertEqual(
                [call.args[2] for call in splits.call_args_list],
                ["train", "validation"],
            )
            result = json.loads(
                (output / "development-selection.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["status"], "development_only")
            self.assertFalse((output / "profile-selection.json").exists())
            self.assertEqual(pointer.read_bytes(), original)
            metadata = json.loads(
                (models / result["model"]["model_id"] / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(metadata["manifest"]["status"], "development_only")
            with patch("evaluate_model.load_bundle", return_value=(None, metadata)):
                with self.assertRaisesRegex(ValueError, "no final test"):
                    evaluate_historical()

    def test_xgboost_development_training_uses_explicit_manifest(self):
        parts, manifest = parts_and_manifest()
        settings = {
            **SETTINGS["xgboost"],
            "training": {
                "max_depths": [2],
                "n_estimators": 4,
                "learning_rate": 0.1,
                "cpu_threads": 1,
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (
                patch.dict(SETTINGS, {"xgboost": settings}),
                patch("train_xgboost.development_manifest", return_value=manifest),
                patch("train_xgboost.approved_training_manifest") as approved,
                patch(
                    "train_xgboost.load_training_split",
                    side_effect=lambda folder, metadata, name: parts[name],
                ) as splits,
                patch("train_xgboost.project_path", side_effect=lambda key: root / key),
                patch(
                    "train_xgboost.git_state",
                    return_value={"commit": "fixture", "dirty": False},
                ),
            ):
                output = train_xgboost(root, 42, development=True)
            approved.assert_not_called()
            self.assertEqual(
                [call.args[2] for call in splits.call_args_list],
                ["train", "validation"],
            )
            result = json.loads(
                (output / "development-selection.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["status"], "development_only")
            self.assertFalse((output / "selection.json").exists())
            self.assertFalse((root / "models" / "xgboost" / "current.json").exists())
            metadata = json.loads(
                (
                    root
                    / "models"
                    / "xgboost"
                    / result["selected_model"]
                    / "metadata.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["purpose"], "development_only")
