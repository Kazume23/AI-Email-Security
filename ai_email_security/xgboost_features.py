import math
from time import perf_counter

import numpy as np

from .keras_evaluation import summarize_predictions, describe_scores


def predict_feature_scores(model, features):
    counts = np.asarray(features.getnnz(axis=1)).ravel()
    valid = counts > 0
    scores = np.full(len(counts), np.nan, dtype=float)
    if valid.any():
        predictions = np.asarray(model.predict_proba(features[valid]), dtype=float)
        if (
            predictions.shape != (int(valid.sum()), 2)
            or not np.isfinite(predictions).all()
            or np.any((predictions < 0) | (predictions > 1))
        ):
            raise ValueError("Invalid XGBoost classifier output")
        scores[valid] = predictions[:, 1]
    return scores, counts


def feature_predictions(model, features, frame):
    started = perf_counter()
    scores, counts = predict_feature_scores(model, features)
    timing = {"inference_seconds": perf_counter() - started}
    columns = ["digest", "group", "label", "source", "category"]
    columns.extend(key for key in ("language", "data_origin") if key in frame)
    rows = frame[columns].to_dict("records")
    for row, score, count in zip(rows, scores, counts, strict=True):
        valid = math.isfinite(score)
        row.update(
            score=float(score) if valid else None,
            status="success" if valid else "error",
            error_code=None if valid else "empty_features",
            known_features=int(count),
        )
    return rows, scores, timing


def summarize_features(rows, thresholds, timing):
    result = summarize_predictions(rows, thresholds, timing)
    result["known_feature_counts"] = describe_scores(rows, "known_features")
    return result
