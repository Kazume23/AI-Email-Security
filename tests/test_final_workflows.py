import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn
import tensorflow as tf
import xgboost

from ai_email_security import keras_client, xgboost_client
from ai_email_security.analyzer import analyze
from ai_email_security.artifacts import sha256_file, write_json
from ai_email_security.comparison import compare
from ai_email_security.config import SETTINGS
from ai_email_security.model_layers import build_classifier
from ai_email_security.ollama_client import MODEL
from ai_email_security.pipeline import analyze_pipeline, analyze_pipeline_text
from ai_email_security.tfidf_features import fit_features
from ai_email_security.xgboost_artifact import save_bundle
from tests.test_demo import VALID


def build_artifact_fixtures(models):
    models.mkdir()
    keras = models / "fixture-keras"
    keras.mkdir()
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=16,
        output_sequence_length=8,
        vocabulary=["meeting", "blue", "circle", "orange", "square"],
    )
    model = build_classifier(
        vectorizer, "average", {"max_tokens": 16, "embedding_dim": 4, "hidden_units": 4}
    )
    model.save(keras / "model.keras")
    thresholds = {"low": 0.3, "high": 0.8}
    write_json(
        keras / "metadata.json",
        {
            "model_id": "fixture-keras",
            "preprocessing": "subject-body-v1",
            "model_sha256": sha256_file(keras / "model.keras"),
            "architecture": "average",
            "dataset_id": "neutral-fixture",
            "thresholds": thresholds,
            "training_languages": ["en"],
            "training_data_origin": "synthetic",
        },
    )
    features = SETTINGS["xgboost"]["features"]
    texts = ["blue circle", "orange square", "blue paper", "orange paper"]
    vectorizer, matrix, _ = fit_features(texts, texts, features)
    parameters = {
        "n_jobs": 1,
        "n_estimators": 3,
        "max_depth": 2,
        "random_state": 42,
        "device": "cpu",
    }
    classifier = xgboost.XGBClassifier(**parameters)
    classifier.fit(matrix, np.array([0, 1, 0, 1]))
    save_bundle(
        models / "xgboost",
        classifier,
        vectorizer,
        features,
        {
            "model_id": "fixture-xgb",
            "experiment_id": "neutral-fixture",
            "dataset_id": "neutral-fixture",
            "thresholds": thresholds,
            "feature_settings": features,
            "parameters": parameters,
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "training_languages": ["en"],
            "training_data_origin": "synthetic",
        },
        texts,
    )
    write_json(models / "current.json", {"bundle": "previous"})
    write_json(models / "xgboost" / "current.json", {"bundle": "previous"})


class FinalWorkflowTests(unittest.TestCase):
    def test_real_serialized_classifier_fixtures_across_old_and_new_analysis_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            models = Path(temporary) / "models"
            build_artifact_fixtures(models)
            before = {
                path: sha256_file(path) for path in models.rglob("*") if path.is_file()
            }
            keras_client._load_bundle.cache_clear()
            xgboost_client._load_bundle.cache_clear()
            self.addCleanup(keras_client._load_bundle.cache_clear)
            self.addCleanup(xgboost_client._load_bundle.cache_clear)
            bundles = {"keras": "fixture-keras", "xgboost": "fixture-xgb"}
            raw = b"Subject: Meeting\n\nblue circle"
            events = []
            response = {
                "done": True,
                "done_reason": "stop",
                "model": MODEL,
                "message": {"content": json.dumps(VALID)},
            }
            with (
                patch.object(keras_client, "project_path", return_value=models),
                patch.object(xgboost_client, "project_path", return_value=models),
                patch(
                    "ai_email_security.ollama_client.http_json",
                    return_value=(response, 200),
                ) as qwen,
            ):
                full = analyze_pipeline(raw, bundles=bundles, progress=events.append)
                pasted = analyze_pipeline_text(
                    "Meeting", "blue circle", bundles=bundles
                )
                single = analyze(raw, engine="keras", bundle_id=bundles["keras"])
                compared = compare(
                    raw, engines=("keras", "xgboost", "qwen"), bundles=bundles
                )
            self.assertEqual(full["status"], "completed")
            self.assertEqual(pasted["status"], "completed")
            self.assertEqual(qwen.call_count, 5)
            for name in bundles:
                item = full["results"][name]
                self.assertEqual(item["status"], "success")
                self.assertEqual(item["model"], bundles[name])
                self.assertGreaterEqual(item["score"], 0)
                self.assertLessEqual(item["score"], 1)
                self.assertAlmostEqual(item["score"], pasted["results"][name]["score"])
                self.assertAlmostEqual(
                    item["score"], compared["results"][name]["score"]
                )
            self.assertAlmostEqual(single["score"], full["results"]["keras"]["score"])
            self.assertIsNone(full["final"]["score"])
            self.assertNotIn("final", compared)
            self.assertEqual(keras_client._load_bundle.cache_info().misses, 1)
            self.assertEqual(xgboost_client._load_bundle.cache_info().misses, 1)
            self.assertIn(
                ("keras_classify", "success"),
                [(event["stage"], event["status"]) for event in events],
            )
            self.assertIn(
                ("xgboost_classify", "success"),
                [(event["stage"], event["status"]) for event in events],
            )
            self.assertEqual(
                before,
                {
                    path: sha256_file(path)
                    for path in models.rglob("*")
                    if path.is_file()
                },
            )
