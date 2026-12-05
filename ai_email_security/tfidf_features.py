import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_features import PREPROCESSING_VERSION

TFIDF_SCHEMA = "tfidf-v1"


def make_vectorizer(settings, vocabulary=None):
    if set(settings) != {"max_features", "min_df", "ngram_max", "sublinear_tf"} or not (
        type(settings["max_features"]) is int
        and 1 <= settings["max_features"] <= 100000
        and type(settings["min_df"]) is int
        and settings["min_df"] >= 1
        and type(settings["ngram_max"]) is int
        and 1 <= settings["ngram_max"] <= 2
        and type(settings["sublinear_tf"]) is bool
    ):
        raise ValueError("Invalid TF-IDF feature settings")
    return TfidfVectorizer(
        max_features=settings["max_features"],
        min_df=settings["min_df"],
        ngram_range=(1, settings["ngram_max"]),
        vocabulary=vocabulary,
        sublinear_tf=settings["sublinear_tf"],
        strip_accents=None,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )


def fit_features(training, validation, settings):
    vectorizer = make_vectorizer(settings)
    train_features = vectorizer.fit_transform(training)
    validation_features = vectorizer.transform(validation)
    return vectorizer, train_features, validation_features


def vectorizer_state(vectorizer, settings):
    return {
        "schema_version": TFIDF_SCHEMA,
        "preprocessing": PREPROCESSING_VERSION,
        "settings": settings,
        "vocabulary": vectorizer.get_feature_names_out().tolist(),
        "idf": vectorizer.idf_.tolist(),
    }


def restore_vectorizer(state):
    if (
        not isinstance(state, dict)
        or set(state)
        != {"schema_version", "preprocessing", "settings", "vocabulary", "idf"}
        or state["schema_version"] != TFIDF_SCHEMA
        or state["preprocessing"] != PREPROCESSING_VERSION
    ):
        raise ValueError("Incompatible TF-IDF artifact")
    vocabulary, weights = state["vocabulary"], state["idf"]
    vectorizer = make_vectorizer(state["settings"])
    if (
        not isinstance(vocabulary, list)
        or not 1 <= len(vocabulary) <= state["settings"]["max_features"]
        or any(
            not isinstance(word, str) or not word or len(word) > 16000
            for word in vocabulary
        )
        or len(set(vocabulary)) != len(vocabulary)
        or not isinstance(weights, list)
        or len(weights) != len(vocabulary)
        or any(type(weight) not in (int, float) for weight in weights)
    ):
        raise ValueError("Invalid TF-IDF vocabulary or weights")
    weights = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid TF-IDF weights")
    vectorizer.set_params(vocabulary=vocabulary)
    vectorizer.idf_ = weights
    return vectorizer
