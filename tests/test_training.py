import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf

from ai_email_security import keras_client
from ai_email_security.config import SETTINGS
from ai_email_security.keras_evaluation import (
    collect_predictions,
    select_candidate,
    summarize_predictions,
)
from ai_email_security.model_layers import build_classifier, text_vectorizer
from evaluate_model import evaluate_frozen, evaluate_profile
from prepare_data import text_digest
from train_model import (
    fit_classifier,
    fit_vocabulary,
    run_training,
    run_profile_training,
    save_candidate,
    vocabulary_hash,
)


def frame(texts, labels):
    return pd.DataFrame(
        {
            "text": texts,
            "label": labels,
            "digest": [text_digest(text) for text in texts],
            "group": [text_digest(text) for text in texts],
            "source": "technical_fixture",
            "category": "toy",
        }
    )


class TrainingTests(unittest.TestCase):
    def test_profile_training_and_frozen_evaluation_on_technical_data(self):
        settings = {
            **SETTINGS["training"],
            "max_tokens": 30,
            "embedding_dim": 4,
            "hidden_units": 4,
            "conv_filters": 4,
            "batch_size": 2,
            "epochs": 1,
        }
        parts = {
            "train": frame(
                ["blue circle", "orange square", "blue paper", "orange paper"],
                [0, 1, 0, 1],
            ),
            "validation": frame(["blue rectangle", "orange rectangle"], [0, 1]),
            "test": frame(["blue triangle", "orange triangle"], [0, 1]),
            "independent": frame(["blue figure", "orange figure"], [0, 1]),
        }
        for name, part in parts.items():
            parts[name] = part.assign(
                language="en",
                data_origin="synthetic",
                campaign="",
                template_id=part["digest"],
            )
        profile = "synthetic_en"
        manifest = {
            "profile": profile,
            "policy": {"languages": ["en"], "data_origin": "synthetic"},
            "source_sha256": "fixture",
            "splits": {"train": {"sha256": "technical"}},
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            pointer = models / "current.json"
            pointer.write_text('{"bundle":"historical"}')
            original = pointer.read_bytes()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (
                patch.dict(SETTINGS, {"training": settings}),
                patch("train_model.approved_profile_manifest", return_value=manifest),
                patch(
                    "train_model.load_profile_split",
                    side_effect=lambda folder, manifest, name: parts[name],
                ) as training_split,
                patch("train_model.project_path", side_effect=lambda key: root / key),
                patch.object(keras_client, "project_path", return_value=models),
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
                patch(
                    "evaluate_model.approved_profile_manifest", return_value=manifest
                ),
                patch(
                    "evaluate_model.load_bundle", wraps=keras_client.load_bundle
                ) as loaded,
            ):
                output = run_profile_training(root, profile, "conv1d", 42)
                self.assertEqual(
                    [call.args[2] for call in training_split.call_args_list],
                    ["train", "validation"],
                )

                def split(folder, manifest, name):
                    loaded.assert_called_once()
                    return parts[name]

                with patch("evaluate_model.load_profile_split", side_effect=split):
                    final = evaluate_profile(output, root, profile)
                summary = json.loads(
                    (final / "summary.json").read_text(encoding="utf-8")
                )
                self.assertEqual(summary["profile"], profile)
                self.assertIn("validation_quality", summary)
                self.assertEqual(summary["data_origin"], "synthetic")
                self.assertIn(
                    "en", summary["models"][0]["independent"]["by"]["language"]
                )
                self.assertEqual(pointer.read_bytes(), original)
            keras_client._load_bundle.cache_clear()

    def test_end_to_end_abc_freeze_on_technical_fixtures(self):
        settings = {
            **SETTINGS["training"],
            "max_tokens": 40,
            "embedding_dim": 4,
            "hidden_units": 4,
            "conv_filters": 4,
            "conv_kernel": 3,
            "batch_size": 2,
            "epochs": 1,
        }
        parts = {
            "train": frame(
                [
                    "blue circle drawing",
                    "orange square drawing",
                    "blue paper shape",
                    "orange paper shape",
                ],
                [0, 1, 0, 1],
            ),
            "validation": frame(["blue circle test", "orange square test"], [0, 1]),
            "test": frame(["blue round figure", "orange round figure"], [0, 1]),
            "independent": frame(
                ["blue painted shape", "orange painted shape"], [0, 1]
            ),
        }
        manifest = {
            "source_sha256": "technical",
            "splits": {"train": {"sha256": "technical"}},
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            pointer = models / "current.json"
            pointer.write_text('{"bundle":"baseline"}')
            original = pointer.read_bytes()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            vectorizer = tf.keras.layers.TextVectorization(
                max_tokens=40,
                output_sequence_length=8,
                vocabulary=["blue", "orange", "shape"],
            )
            baseline = build_classifier(vectorizer, "average", settings)
            info = {
                "model_id": "baseline",
                "architecture": "average",
                "preprocessing": "subject-body-v1",
                "thresholds": {"low": 0.3, "high": 0.7},
                "settings": {**settings, "sequence_length": 8},
                "vocabulary_sha256": vocabulary_hash(vectorizer.get_vocabulary()),
            }
            save_candidate(baseline, info, parts["validation"]["text"].tolist(), models)
            policy = {
                **SETTINGS["experiment"],
                "baseline_id": "baseline",
                "baseline_sha256": info["model_sha256"],
            }
            with (
                patch.dict(SETTINGS, {"training": settings, "experiment": policy}),
                patch("train_model.approved_manifest", return_value=manifest),
                patch(
                    "train_model.load_split",
                    side_effect=lambda folder, manifest, name: parts[name],
                ) as training_split,
                patch("train_model.project_path", side_effect=lambda key: root / key),
                patch.object(keras_client, "project_path", return_value=models),
                patch(
                    "train_model.tf.config.threading.set_intra_op_parallelism_threads"
                ),
                patch(
                    "train_model.tf.config.threading.set_inter_op_parallelism_threads"
                ),
                patch(
                    "train_model.git_state",
                    return_value={
                        "commit": "technical",
                        "dirty": False,
                        "diff_sha256": None,
                    },
                ),
                patch("evaluate_model.approved_manifest", return_value=manifest),
                patch(
                    "evaluate_model.load_bundle", wraps=keras_client.load_bundle
                ) as frozen_load,
            ):
                output = run_training(root, "abc")
                self.assertEqual(
                    [call.args[2] for call in training_split.call_args_list],
                    ["train", "validation"],
                )
                selection = json.loads(
                    (output / "selection.json").read_text(encoding="utf-8")
                )
                self.assertEqual(len(selection["models"]), 7)
                self.assertEqual(
                    len(
                        {
                            entry["vocabulary_sha256"]
                            for entry in selection["models"]
                            if entry["model_id"] != "baseline"
                        }
                    ),
                    1,
                )
                selection_path = output / "selection.json"
                modified = {
                    **selection,
                    "selected_model": next(
                        model["model_id"]
                        for model in selection["models"]
                        if model["model_id"] != selection["selected_model"]
                    ),
                }
                selection_path.write_text(json.dumps(modified), encoding="utf-8")
                with patch("evaluate_model.load_split") as load:
                    with self.assertRaisesRegex(ValueError, "validation protocol"):
                        evaluate_frozen(output, root)
                    load.assert_not_called()
                selection_path.write_text(json.dumps(selection), encoding="utf-8")

                def final_split(folder, manifest, name):
                    self.assertEqual(frozen_load.call_count, 7)
                    return parts[name]

                with patch("evaluate_model.load_split", side_effect=final_split):
                    final = evaluate_frozen(output, root)
                summary = json.loads(
                    (final / "summary.json").read_text(encoding="utf-8")
                )
                self.assertEqual(len(summary["models"]), 7)
                self.assertEqual(summary["selected_model"], selection["selected_model"])
                self.assertEqual(pointer.read_bytes(), original)
                with self.assertRaises(FileExistsError):
                    evaluate_frozen(output, root)
            keras_client._load_bundle.cache_clear()

    def test_both_architectures_train_and_serialize_without_activation(self):
        settings = {
            "max_tokens": 40,
            "embedding_dim": 8,
            "hidden_units": 4,
            "conv_filters": 4,
            "conv_kernel": 3,
            "batch_size": 2,
            "learning_rate": 0.001,
            "epochs": 1,
            "patience": 3,
        }
        training = frame(
            [
                "blue circle drawing",
                "orange square drawing",
                "blue round paper shape",
                "orange rectangle colored paper shape today",
            ],
            [0, 1, 0, 1],
        )
        validation = frame(["blue circle novelty", "orange square novelty"], [0, 1])
        features = fit_vocabulary(training, settings, [4, 8], 0.95)
        self.assertEqual(features["sequence_length"], 8)
        self.assertNotIn("novelty", features["vocabulary"])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            pointer = folder / "current.json"
            pointer.write_text('{"bundle":"historical"}', encoding="utf-8")
            original = pointer.read_bytes()
            with patch.object(keras_client, "project_path", return_value=folder):
                for architecture in ("average", "conv1d"):
                    model, history, seconds = fit_classifier(
                        training,
                        validation,
                        architecture,
                        42,
                        settings,
                        features,
                        verbose=0,
                    )
                    self.assertTrue(np.isfinite(history["loss"]).all())
                    self.assertGreaterEqual(seconds, 0)
                    self.assertEqual(
                        vocabulary_hash(text_vectorizer(model).get_vocabulary()),
                        features["vocabulary_sha256"],
                    )
                    metadata = {
                        "model_id": architecture,
                        "architecture": architecture,
                        "preprocessing": "subject-body-v1",
                        "vocabulary_sha256": features["vocabulary_sha256"],
                        "thresholds": {"low": 0.3, "high": 0.7},
                    }
                    save_candidate(model, metadata, validation["text"].tolist(), folder)
                    restored, loaded = keras_client.load_bundle(architecture)
                    self.assertEqual(loaded["model_id"], architecture)
                    rows, timing = collect_predictions(restored, validation, 2)
                    self.assertEqual(len(rows), 2)
                    self.assertTrue(all(row["status"] == "success" for row in rows))
                    self.assertEqual(pointer.read_bytes(), original)
                    report = summarize_predictions(rows, metadata["thresholds"], timing)
                    self.assertEqual(report["coverage"], 1.0)
            keras_client._load_bundle.cache_clear()

    def test_rejected_corpus_and_missing_freeze_stop_before_training_or_test(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "manifest.json").write_text(json.dumps({"status": "audit_only"}))
            with patch("train_model.fit_classifier") as fit:
                with self.assertRaises(ValueError):
                    run_training(folder, "abc")
                fit.assert_not_called()
            with patch("evaluate_model.load_split") as load:
                with self.assertRaises(FileNotFoundError):
                    evaluate_frozen(folder, folder)
                load.assert_not_called()

    def test_selection_recall_constraint_and_tie(self):
        def result(identifier, architecture, seed, fpr, recall):
            return {
                "model_id": identifier,
                "architecture": architecture,
                "settings": {"seed": seed},
                "validation": {
                    "coverage": 1,
                    "warnings": {
                        "fpr": fpr,
                        "recall": recall,
                        "precision": 0.5,
                        "f1": 0.6,
                    },
                },
            }

        seeds = [42, 43, 44]
        baseline = result("A", "average", 42, 0.5, 0.8)
        runs = [
            result(f"{arch}-{seed}", arch, seed, 0.2, 0.8)
            for arch in ("average", "conv1d")
            for seed in seeds
        ]
        self.assertEqual(
            select_candidate(baseline, runs, seeds)["selected_model"], "average-42"
        )
        runs[0]["validation"]["warnings"]["recall"] = 0.7
        self.assertEqual(
            select_candidate(baseline, runs, seeds)["selected_model"], "conv1d-42"
        )
        runs[3]["validation"]["warnings"]["recall"] = 0.7
        self.assertEqual(select_candidate(baseline, runs, seeds)["selected_model"], "A")
