import unittest

from ai_email_security.evaluation import evaluate_scores, score_calibration
from ai_email_security.experiment_summary import summarize


class ScoreCalibrationTests(unittest.TestCase):
    def test_equal_width_bins_include_boundaries_and_correct_weighting(self):
        result = score_calibration([0, 1, 0, 1], [0.0, 0.1, 0.9, 1.0], 5)
        self.assertEqual(result["status"], "computed")
        self.assertEqual(result["bin_count"], 10)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["coverage"], 0.8)
        self.assertEqual(result["classes"], {"0": 2, "1": 2})
        self.assertAlmostEqual(result["brier_score"], 0.405)
        self.assertAlmostEqual(result["expected_calibration_error"], 0.45)
        self.assertEqual([item["lower"] for item in result["bins"]], [0.0, 0.1, 0.9])
        last = result["bins"][-1]
        self.assertEqual(last["upper"], 1.0)
        self.assertEqual(last["count"], 2)
        self.assertAlmostEqual(last["mean_score"], 0.95)
        self.assertEqual(last["observed_positive_rate"], 0.5)

    def test_empty_single_class_and_invalid_input(self):
        for labels, scores, status in (
            ([], [], "no_scores"),
            ([1], [0.8], "single_class"),
        ):
            result = score_calibration(labels, scores, 2)
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["brier_score"])
            self.assertIsNone(result["expected_calibration_error"])
            self.assertEqual(result["bins"], [])
        self.assertIsNone(score_calibration([], [], 0)["coverage"])
        for labels, scores in (
            ([0, 1], [0.5]),
            ([0, 2], [0.5, 0.5]),
            ([0, 1], [0.5, float("nan")]),
            ([0, 1], [0.5, 1.1]),
        ):
            with self.assertRaises(ValueError):
                score_calibration(labels, scores, 2)

    def test_classifier_analysis_excludes_missing_scores_and_keeps_thresholds(self):
        labels, scores = [0, 1, 0, 1], [0.2, 0.8, float("nan"), 2.0]
        first = evaluate_scores(labels, scores, {"low": 0.4, "high": 0.6})
        second = evaluate_scores(labels, scores, {"low": 0.1, "high": 0.3})
        self.assertEqual(first["analysis_errors"], 2)
        self.assertNotEqual(first["warnings"], second["warnings"])
        self.assertEqual(first["score_calibration"], second["score_calibration"])
        calibration = first["score_calibration"]
        self.assertEqual(calibration["coverage"], 0.5)
        self.assertAlmostEqual(calibration["brier_score"], 0.04)
        self.assertAlmostEqual(calibration["expected_calibration_error"], 0.2)

    def test_comparison_respects_model_coverage_and_shared_cases(self):
        names = ("keras", "xgboost", "qwen")
        rows = []
        for label, score, language, qwen_status in (
            (0, 0.2, "en", "success"),
            (1, 0.8, "en", "success"),
            (1, 0.9, "pl", "unavailable"),
        ):
            verdict = "suspicious" if label else "safe"
            valid = {"status": "success", "verdict": verdict, "score": score}
            rows.append(
                {
                    "label": label,
                    "language": language,
                    "results": {
                        "keras": valid,
                        "xgboost": {**valid, "score": 0.5},
                        "qwen": {
                            "status": qwen_status,
                            "verdict": verdict if qwen_status == "success" else None,
                            "score": None,
                        },
                    },
                }
            )
        summary = summarize(rows, names=names)
        overall = summary["score_calibration"]
        shared = summary["shared_successful"]["score_calibration"]
        self.assertEqual(overall["keras"]["count"], 3)
        self.assertEqual(shared["keras"]["count"], 2)
        self.assertEqual(shared["xgboost"]["brier_score"], 0.25)
        self.assertEqual(shared["xgboost"]["expected_calibration_error"], 0.0)
        self.assertIsNone(overall["qwen"]["brier_score"])
        self.assertEqual(overall["qwen"]["status"], "no_scores")
        polish = summary["groups"]["language"]["pl"]["score_calibration"]
        self.assertEqual(polish["keras"]["status"], "single_class")
        self.assertIsNone(polish["keras"]["expected_calibration_error"])
