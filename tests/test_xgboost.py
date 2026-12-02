import copy
import json
import unittest

import numpy as np

from ai_email_security.config import SETTINGS
from ai_email_security.text_features import prepare_text
from ai_email_security.tfidf_features import (
    fit_features,
    restore_vectorizer,
    vectorizer_state,
)


class TfidfTests(unittest.TestCase):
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
