import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from ai_email_security.artifacts import sha256_file
from ai_email_security.experiment_charts import (
    CHART_TITLES,
    build_charts,
    export_visualizations,
)
from ai_email_security.experiment_summary import summarize
from ai_email_security.research_reports import (
    load_experiment,
    metric_csv,
    metric_records,
)


NAMES = ("keras-a", "qwen-full", "layered")


def fixture_report(folder):
    folder.mkdir()
    rows = []
    for index, (label, language, origin, generation, score) in enumerate(
        (
            (0, "en", "real", "not_generated", 0.1),
            (1, "en", "synthetic", "ai_generated", 0.8),
            (0, "pl", "synthetic", "ai_modified", 0.2),
            (1, "pl", "real", "not_generated", 0.9),
        )
    ):
        verdict = "safe" if label == 0 else "suspicious"
        common = {
            "status": "success",
            "execution_status": "completed",
            "verdict": verdict,
            "seconds": 1.0,
            "component_seconds": 2.0,
        }
        rows.append(
            {
                "id": f"fixture-{index}",
                "label": label,
                "language": language,
                "data_origin": origin,
                "ai_generation": generation,
                "generation_method": generation,
                "category": "fixture-positive" if label else "fixture-negative",
                "source": "fixture",
                "results": {
                    "keras-a": {**common, "score": score},
                    "qwen-full": {**common, "score": None},
                    "layered": {**common, "score": None},
                },
                "unused_private_fixture": "PRIVATE-MARKER",
            }
        )
    (folder / "cases.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    (folder / "cases.csv").write_text("id,label\nfixture-0,0\n", encoding="utf-8")
    summary = summarize(rows, names=NAMES)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    info = {
        "run_id": folder.name,
        "dataset_kind": "demonstration",
        "status": "completed",
        "configuration_order": list(NAMES),
        "configurations": [
            {"id": "keras-a", "kind": "standalone"},
            {"id": "qwen-full", "kind": "standalone"},
            {"id": "layered", "kind": "layered"},
        ],
        "output_hashes": {
            name: sha256_file(folder / name)
            for name in ("cases.jsonl", "cases.csv", "summary.json")
        },
    }
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    return folder


def rewrite_summary(folder, summary):
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    info_path = folder / "run.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["output_hashes"]["summary.json"] = sha256_file(folder / "summary.json")
    info_path.write_text(json.dumps(info), encoding="utf-8")


class VisualizationTests(unittest.TestCase):
    def test_actual_local_svg_export_and_metric_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = fixture_report(Path(temp) / "fixture")
            report = load_experiment(folder)
            self.assertEqual(report["integrity"], "checksums_verified")
            charts, unavailable = build_charts(report)
            self.assertEqual(set(charts), set(CHART_TITLES))
            self.assertFalse(unavailable)
            target = export_visualizations(folder)
            index = json.loads(
                (target / "visualizations.json").read_text(encoding="utf-8")
            )
            self.assertEqual(set(index["charts"]), set(CHART_TITLES))
            for entry in index["charts"].values():
                self.assertEqual(entry["status"], "success", entry)
                svg = (target / entry["svg"]).read_text(encoding="utf-8")
                self.assertIn("<svg", svg)
                self.assertIn("Demonstracja", svg)
                self.assertNotIn("PRIVATE-MARKER", svg)
                self.assertEqual(
                    sha256_file(target / entry["svg"]), entry["svg_sha256"]
                )
                spec = (target / entry["spec"]).read_text(encoding="utf-8")
                self.assertNotIn("PRIVATE-MARKER", spec)
            self.assertIn(
                "shared_successful",
                (target / "metrics.csv").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "language,pl",
                (target / "group-metrics.csv").read_text(encoding="utf-8"),
            )
            self.assertNotIn("PRIVATE-MARKER", metric_csv(report, grouped=True))
            overall = {
                row["configuration"]: row
                for row in metric_records(report)
                if row["dimension"] == "overall"
            }
            self.assertAlmostEqual(overall["keras-a"]["brier_score"], 0.025)
            self.assertAlmostEqual(
                overall["keras-a"]["expected_calibration_error"], 0.15
            )
            self.assertIsNone(overall["qwen-full"]["brier_score"])
            self.assertIn("expected_calibration_error", metric_csv(report))

    def test_missing_scores_and_corrupt_report(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = fixture_report(Path(temp) / "fixture")
            report = load_experiment(folder)
            for row in report["rows"]:
                row["results"]["keras-a"]["score"] = None
            report["summary"] = summarize(report["rows"], names=NAMES)
            charts, unavailable = build_charts(report)
            for name in ("scores", "precision_recall", "roc", "calibration"):
                self.assertNotIn(name, charts)
                self.assertIn(name, unavailable)
            (folder / "cases.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_experiment(folder)

    def test_legacy_report_and_calibration_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = fixture_report(Path(temp) / "fixture")
            current = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            legacy = deepcopy(current)
            legacy.pop("score_calibration")
            legacy["shared_successful"].pop("score_calibration")
            for partitions in legacy["groups"].values():
                for section in partitions.values():
                    section.pop("score_calibration")
                    section["shared_successful"].pop("score_calibration")
            rewrite_summary(folder, legacy)
            restored = load_experiment(folder)
            self.assertEqual(restored["integrity"], "checksums_verified")
            self.assertNotIn("score_calibration", restored["stored_summary"])
            self.assertEqual(
                restored["summary"]["score_calibration"], current["score_calibration"]
            )
            self.assertIn("calibration", build_charts(restored)[0])
            changed = deepcopy(current)
            changed["groups"]["language"]["en"]["score_calibration"]["keras-a"][
                "brier_score"
            ] = 1.0
            rewrite_summary(folder, changed)
            with self.assertRaisesRegex(ValueError, "Stored metrics"):
                load_experiment(folder)
