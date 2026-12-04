import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tensorflow as tf

from ai_email_security import keras_client
from ai_email_security.model_layers import build_classifier
from ai_email_security.ollama_client import EngineUnavailable


class ModelSelectionTests(unittest.TestCase):
    def test_select_bundle_and_refresh_pointer_without_retraining(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name, architecture in (("old", "average"), ("new", "conv1d")):
                target = folder / name
                target.mkdir()
                vectorizer = tf.keras.layers.TextVectorization(
                    max_tokens=16,
                    output_sequence_length=8,
                    vocabulary=["hello", "world"],
                )
                model = build_classifier(
                    vectorizer,
                    architecture,
                    {"max_tokens": 16, "embedding_dim": 4, "hidden_units": 4},
                )
                path = target / "model.keras"
                model.save(path)
                metadata = {
                    "model_id": name,
                    "preprocessing": "subject-body-v1",
                    "thresholds": {"low": 0.2, "high": 0.8},
                    "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                (target / "metadata.json").write_text(
                    json.dumps(metadata), encoding="utf-8"
                )
            pointer = folder / "current.json"
            pointer.write_text('{"bundle":"old"}', encoding="utf-8")
            with (
                patch.object(keras_client, "project_path", return_value=folder),
                patch.dict(keras_client.SETTINGS, {"keras": {"bundle": "current"}}),
            ):
                old_model, old_metadata = keras_client.load_bundle()
                self.assertEqual(old_metadata["model_id"], "old")
                self.assertIs(old_model, keras_client.load_bundle()[0])
                self.assertEqual(keras_client.load_bundle("new")[1]["model_id"], "new")
                self.assertIs(old_model, keras_client.load_bundle("old")[0])
                self.assertEqual(json.loads(pointer.read_text())["bundle"], "old")
                pointer.write_text('{"bundle":"new"}', encoding="utf-8")
                self.assertEqual(keras_client.load_bundle()[1]["model_id"], "new")
                with patch.dict(keras_client.SETTINGS, {"keras": {"bundle": "old"}}):
                    self.assertEqual(keras_client.load_bundle()[1]["model_id"], "old")
                with self.assertRaises(EngineUnavailable):
                    keras_client.load_bundle("../old")
                metadata_path = folder / "new" / "metadata.json"
                loaded = keras_client.load_bundle("new")[1]
                with self.assertRaises(EngineUnavailable):
                    keras_client.load_bundle("new", expected_hash="wrong")
                self.assertEqual(loaded["model_id"], "new")
                metadata = json.loads(metadata_path.read_text())
                metadata["model_sha256"] = "invalid"
                metadata_path.write_text(json.dumps(metadata))
                with self.assertRaises(EngineUnavailable):
                    keras_client.load_bundle("new")
            keras_client._load_bundle.cache_clear()
