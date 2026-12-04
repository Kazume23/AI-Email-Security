import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_email_security.config import SETTINGS
from ai_email_security.text_features import prepare_text
from ai_email_security.tfidf_features import (
    fit_features,
    restore_vectorizer,
    vectorizer_state,
)
from ai_email_security.artifacts import artifact_fingerprint, sha256_file
from ai_email_security.xgboost_artifact import read_bundle
from ai_email_security import xgboost_client
from ai_email_security.analyzer import analyze_text
from ai_email_security.ollama_client import AnalysisError, EngineUnavailable
from ai_email_security.xgboost_features import predict_feature_scores
from prepare_data import text_digest
from train_xgboost import run_training
from evaluate_xgboost import evaluate_frozen


def fixture(texts, labels):
    digests = [text_digest(text) for text in texts]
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
        }
    )


class TfidfTests(unittest.TestCase):
    def test_unapproved_data_cannot_start_training(self):
        with (
            patch(
                "train_xgboost.approved_training_manifest",
                side_effect=ValueError("rejected"),
            ),
            patch("train_xgboost.fit_features") as fit,
        ):
            with self.assertRaises(ValueError):
                run_training(Path("rejected"), 42)
            fit.assert_not_called()

    def test_training_uses_explicit_approved_splits_and_native_serialization(self):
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
            "validation": fixture(
                ["blue circle drawing", "orange square drawing"], [0, 1]
            ),
            "test": fixture(["blue shape painting", "orange shape painting"], [0, 1]),
            "independent": fixture(
                ["blue paper design", "orange paper design"], [0, 1]
            ),
        }
        manifest = {
            "source_sha256": "fixture",
            "splits": {"train": {"sha256": "technical"}},
        }
        settings = {
            **SETTINGS["xgboost"],
            "training": {
                "max_depths": [2, 3],
                "n_estimators": 4,
                "learning_rate": 0.1,
                "cpu_threads": 1,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "models"
            models.mkdir()
            pointer = models / "current.json"
            pointer.write_text('{"bundle":"previous"}')
            original = pointer.read_bytes()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (
                patch.dict(SETTINGS, {"xgboost": settings}),
                patch(
                    "train_xgboost.approved_training_manifest", return_value=manifest
                ),
                patch(
                    "train_xgboost.load_training_split",
                    side_effect=lambda folder, manifest, name: parts[name],
                ) as splits,
                patch("train_xgboost.project_path", side_effect=lambda key: root / key),
                patch(
                    "train_xgboost.git_state",
                    return_value={"commit": "fixture", "dirty": False},
                ),
            ):
                output = run_training(root, 42)
                self.assertEqual(
                    [call.args[2] for call in splits.call_args_list],
                    ["train", "validation"],
                )
                selection = json.loads(
                    (output / "selection.json").read_text(encoding="utf-8")
                )
                bundle_id = selection["selected_model"]
                bundle = models / "xgboost" / bundle_id
                self.assertEqual(
                    selection["metadata_sha256"], sha256_file(bundle / "metadata.json")
                )
                alias = bundle / ".." / bundle_id
                self.assertEqual(
                    artifact_fingerprint(alias, ("metadata.json", "model.ubj")),
                    artifact_fingerprint(bundle, ("metadata.json", "model.ubj")),
                )
                model, vectorizer, metadata = read_bundle(
                    alias, bundle_id, selection["metadata_sha256"]
                )
                self.assertEqual(metadata["model_id"], bundle_id)
                self.assertNotIn("drawing", vectorizer.vocabulary_)
                scores, counts = predict_feature_scores(
                    model, vectorizer.transform(["blue circle drawing", "unseenword"])
                )
                self.assertTrue(np.isfinite(scores[0]))
                self.assertTrue(np.isnan(scores[1]))
                self.assertEqual(counts[1], 0)
                self.assertEqual(pointer.read_bytes(), original)
                self.assertFalse((models / "xgboost" / "current.json").exists())
                selection_path = output / "selection.json"
                modified = {**selection, "selected_depth": 100}
                selection_path.write_text(json.dumps(modified), encoding="utf-8")
                with (
                    patch(
                        "evaluate_xgboost.approved_training_manifest",
                        return_value=manifest,
                    ),
                    patch("evaluate_xgboost.load_training_split") as load_split,
                ):
                    with self.assertRaisesRegex(ValueError, "validation rule"):
                        evaluate_frozen(output, root)
                    load_split.assert_not_called()
                selection_path.write_text(json.dumps(selection), encoding="utf-8")
                with (
                    patch(
                        "evaluate_xgboost.approved_training_manifest",
                        return_value=manifest,
                    ),
                    patch(
                        "evaluate_xgboost.project_path",
                        side_effect=lambda key: root / key,
                    ),
                    patch("evaluate_xgboost.read_bundle", wraps=read_bundle) as loaded,
                ):

                    def load_final(folder, manifest, name):
                        loaded.assert_called_once()
                        return parts[name]

                    with patch(
                        "evaluate_xgboost.load_training_split", side_effect=load_final
                    ):
                        final = evaluate_frozen(output, root)
                        with self.assertRaises(FileExistsError):
                            evaluate_frozen(output, root)
                final_report = json.loads(
                    (final / "summary.json").read_text(encoding="utf-8")
                )
                self.assertEqual(final_report["model_id"], bundle_id)
                self.assertEqual(final_report["independent"]["count"], 2)
                with self.assertRaises(ValueError):
                    read_bundle(bundle, bundle_id, "incorrect")
                with patch.object(xgboost_client, "project_path", return_value=models):
                    with self.assertRaises(EngineUnavailable):
                        analyze_text("Blue", "Circle drawing", engine="xgboost")
                    report = analyze_text(
                        "Blue", "Circle drawing", engine="xgboost", bundle_id=bundle_id
                    )
                    self.assertAlmostEqual(report["score"], scores[0], places=6)
                    self.assertEqual(report["model"], bundle_id)
                    first = xgboost_client.load_bundle(bundle_id)[0]
                    self.assertIs(first, xgboost_client.load_bundle(bundle_id)[0])
                    with self.assertRaisesRegex(AnalysisError, "znanych cech"):
                        analyze_text(
                            "Unseenword", "", engine="xgboost", bundle_id=bundle_id
                        )
                    (bundle / "vectorizer.json").write_text("{}", encoding="utf-8")
                    with self.assertRaises(EngineUnavailable):
                        xgboost_client.load_bundle(bundle_id)
                xgboost_client._load_bundle.cache_clear()

    def test_feature_fit_uses_only_training_and_preserves_polish(self):
        training = [
            prepare_text("Żółć", "Niebieskie koło"),
            prepare_text("Blue", "Orange square"),
        ]
        validation = [prepare_text("Żółć", "novelvalidation")]
        options = SETTINGS["xgboost"]["features"]
        vectorizer, train, valid = fit_features(training, validation, options)
        self.assertIn("żółć", vectorizer.vocabulary_)
        self.assertNotIn("novelvalidation", vectorizer.vocabulary_)
        self.assertEqual(train.shape[1], valid.shape[1])
        state = json.loads(json.dumps(vectorizer_state(vectorizer, options)))
        restored = restore_vectorizer(state)
        np.testing.assert_allclose(
            restored.transform(validation).toarray(), valid.toarray(), atol=1e-7
        )
        self.assertEqual(restored.transform(["novelvalidation"]).nnz, 0)
        for change in (
            {"preprocessing": "other"},
            {"vocabulary": ["duplicate", "duplicate"]},
            {"idf": [float("nan")] * len(state["idf"])},
            {"idf": [0] * len(state["idf"])},
        ):
            broken = copy.deepcopy(state)
            broken.update(change)
            with self.assertRaises(ValueError):
                restore_vectorizer(broken)
