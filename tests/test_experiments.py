import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_email_security.experiments import read_manifest, run_experiment, summarize
from ai_email_security.experiment_configs import (
    read_configurations,
    validate_configurations,
)
from ai_email_security.pipeline import prepare_eml
from ai_email_security.research_provenance import case_provenance, note_language
from ai_email_security.comparison import compare
from tests.test_demo import VALID


class ExperimentTests(unittest.TestCase):
    def test_declared_language_and_origin_are_not_inferred_from_the_message(self):
        case = {
            "id": "public-case",
            "label": 0,
            "language": "pl",
            "data_origin": "synthetic",
            "generation_method": "LLM-generated",
            "generator": "reported-generator",
        }
        row = case_provenance(case)
        note_language(row, {"code": "en", "status": "estimated"})
        self.assertEqual(row["language"], "pl")
        self.assertEqual(row["language_detected"], "en")
        self.assertEqual(row["language_basis"], "declared")
        self.assertEqual(row["ai_generation"], "ai_generated")
        self.assertEqual(row["provenance_status"], "operator_declared")
        generated = case_provenance({**case, "generator": "Qwen3:4b"})
        self.assertTrue(generated["qwen_generator_reported"])
        self.assertFalse(row["qwen_generator_reported"])
        unknown = case_provenance({"id": "unknown", "label": 0})
        note_language(unknown, {"code": "en", "status": "estimated"})
        self.assertEqual(unknown["language_basis"], "detected")
        self.assertEqual(unknown["data_origin"], "unknown")
        self.assertEqual(unknown["ai_generation"], "unknown")

    def test_metrics_and_denominators(self):
        rows = []
        for label, verdict in [
            (0, "safe"),
            (0, "dangerous"),
            (1, "safe"),
            (1, "suspicious"),
        ]:
            rows.append(
                {
                    "label": label,
                    "agreement": True,
                    "results": {
                        name: {"status": "success", "verdict": verdict, "seconds": 1.0}
                        for name in ("keras", "qwen")
                    },
                }
            )
        metrics = summarize(rows)
        for item in metrics["engines"].values():
            self.assertEqual(item["fpr"], 0.5)
            self.assertEqual(item["recall"], 0.5)
            self.assertEqual(item["f1"], 0.5)
        self.assertEqual(metrics["agreement_rate"], 1)
        self.assertIsNone(summarize([])["engines"]["qwen"]["fpr"])
        rows[0]["results"]["qwen"]["status"] = "unavailable"
        rows[0]["agreement"] = None
        self.assertEqual(summarize(rows)["agreement_denominator"], 3)
        self.assertEqual(summarize(rows)["engines"]["qwen"]["coverage"], 0.75)
        shared = summarize(rows)["shared_successful"]
        self.assertEqual(shared["count"], 3)
        self.assertEqual(shared["classes"], {"0": 1, "1": 2})
        self.assertEqual(shared["engines"]["keras"]["fpr"], 1)

    def test_scored_metrics_operational_abstentions_and_strata(self):
        examples = [
            (0, "safe", 0.1, "en", "real", "not_generated", "success"),
            (0, "dangerous", 0.8, "pl", "synthetic", "ai_generated", "success"),
            (1, "suspicious", 0.9, "en", "real", "not_generated", "success"),
            (1, "safe", 0.2, "pl", "synthetic", "ai_modified", "success"),
            (1, None, None, "pl", "unknown", "unknown", "unavailable"),
            (0, None, None, "en", "real", "not_generated", "error"),
        ]
        rows = []
        for index, (
            label,
            verdict,
            score,
            language,
            origin,
            generation,
            status,
        ) in enumerate(examples):
            keras = {
                "status": status,
                "verdict": verdict,
                "score": score,
                "seconds": 1.0,
                "component_seconds": 2.0,
            }
            qwen = {**keras, "score": None}
            if index == 2:
                qwen.update(
                    execution_status="limited",
                    stages={"keras": {"status": "unavailable"}},
                )
            rows.append(
                {
                    "label": label,
                    "language": language,
                    "data_origin": origin,
                    "ai_generation": generation,
                    "qwen_generator_reported": index == 1,
                    "source": "fixture",
                    "category": "fixture",
                    "input_error": "input_error" if index == 5 else None,
                    "results": {"keras": keras, "qwen": qwen},
                }
            )
        result = summarize(rows)
        self.assertEqual(result["reported_qwen_generator_count"], 1)
        self.assertTrue(result["limitations"])
        keras, qwen = result["engines"]["keras"], result["engines"]["qwen"]
        self.assertEqual(keras["accuracy"], 0.5)
        self.assertEqual(keras["fnr"], 0.5)
        self.assertEqual(keras["roc_auc"], 0.75)
        self.assertIsNotNone(keras["pr_auc"])
        self.assertEqual(keras["scored_count"], 4)
        self.assertEqual(keras["denominators"]["recall"], 2)
        self.assertEqual(keras["operational"]["all_case_correct_rate"], 2 / 6)
        self.assertEqual(keras["operational"]["all_attack_detection_rate"], 1 / 3)
        self.assertEqual(keras["operational"]["unresolved_positive"], 1)
        self.assertEqual(keras["operational"]["unresolved_negative"], 1)
        self.assertEqual(keras["rejected"], 1)
        self.assertEqual(keras["mean_seconds"], 2.0)
        self.assertIsNone(qwen["roc_auc"])
        self.assertIsNone(qwen["pr_auc"])
        self.assertEqual(qwen["limited_executions"], 1)
        self.assertEqual(qwen["stage_unavailable"], 1)
        self.assertFalse(qwen["warning_quality"]["passes"])
        self.assertEqual(result["groups"]["language"]["pl"]["count"], 3)
        self.assertEqual(result["groups"]["data_origin"]["synthetic"]["count"], 2)
        self.assertEqual(result["groups"]["ai_generation"]["ai_generated"]["count"], 1)
        self.assertIsNone(
            result["groups"]["ai_generation"]["ai_generated"]["engines"]["keras"][
                "roc_auc"
            ]
        )
        self.assertEqual(result["shared_successful"]["count"], 4)

    def test_manifest_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.jsonl"
            for cases in [
                [{"id": "a", "path": "a.eml"}],
                [{"id": "a", "path": "a.eml", "label": 0}] * 2,
                [{"id": "a", "path": "a.eml", "label": 0, "language": "invalid"}],
                [{"id": "a", "path": "a.eml", "label": 0, "source": "two\nlines"}],
                [
                    {
                        "id": "a",
                        "path": "a.eml",
                        "label": 0,
                        "data_origin": "real",
                        "generation_method": "ai_generated",
                    }
                ],
            ]:
                path.write_text("\n".join(json.dumps(case) for case in cases))
                with self.assertRaises(ValueError):
                    read_manifest(path)

    def test_private_export_limit_and_separate_runs(self):
        with (
            patch(
                "ai_email_security.analyzer.analyze_with_model",
                return_value={**VALID, "explanation": "PRIVATE-TEXT"},
            ),
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "fake"}),
            ),
        ):
            report = compare(b"Subject: demo\n\nHello")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.eml").write_bytes(b"Subject: PRIVATE-TEXT\n\nPRIVATE-TEXT")
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps({"id": str(i), "path": "a.eml", "label": 0})
                    for i in range(12)
                )
            )
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value={"version": "test", "digest": "a" * 64},
                ),
                patch(
                    "ai_email_security.experiments.compare", return_value=report
                ) as comparison,
            ):
                first = run_experiment(manifest, "demonstration")
                self.assertEqual(comparison.call_count, 10)
                second = run_experiment(manifest, "independent", 1)
            self.assertNotEqual(first, second)
            for path in first.iterdir():
                self.assertNotIn("PRIVATE-TEXT", path.read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads((first / "summary.json").read_text())["dataset_kind"],
                "demonstration",
            )
            self.assertEqual(len((first / "cases.jsonl").read_text().splitlines()), 10)
            info = json.loads((second / "run.json").read_text())
            self.assertEqual(
                info["independence"]["keras_training_overlap"], "not_verified"
            )
            self.assertTrue(info["ollama_snapshot_consistent"])

    def test_rejected_input_is_not_model_error_or_verdict(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"id": "missing", "label": 0, "path": "missing.eml"})
            )
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch("ai_email_security.experiments.ollama_snapshot", return_value={}),
                patch("ai_email_security.experiments.compare") as comparison,
            ):
                folder = run_experiment(manifest, "demonstration")
                comparison.assert_not_called()
            report = json.loads((folder / "summary.json").read_text())
            self.assertEqual(report["input_errors"], 1)
            self.assertEqual(report["engines"]["keras"]["engine_errors"], 0)
            self.assertIsNone(report["engines"]["keras"]["fpr"])
            self.assertEqual(report["shared_successful"]["count"], 0)

    def test_named_configurations_use_fixed_bundles_and_one_input_preparation(self):
        def artifact(engine, name, bundle_id):
            return {
                "id": name,
                "kind": "standalone",
                "engine": engine,
                "input_profile": "subject_body",
                "bundle_id": bundle_id,
            }

        def score(mail, bundle_id):
            return VALID, {
                "model": bundle_id,
                "score": 0.6,
                "thresholds": {"low": 0.3, "high": 0.8},
            }

        configs = [
            artifact("keras", "keras-a", "historical"),
            artifact("keras", "keras-b", "trained-average"),
            artifact("keras", "keras-c", "trained-conv"),
            artifact("xgboost", "xgb", "trained-xgb"),
            {
                "id": "qwen-text",
                "kind": "standalone",
                "engine": "qwen",
                "input_profile": "subject_body",
            },
            {
                "id": "qwen-full",
                "kind": "standalone",
                "engine": "qwen",
                "input_profile": "existing_systems",
            },
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "case.eml").write_bytes(
                b"Subject: Meeting\nFrom: a@example.invalid\n\nPRIVATE-MARKER"
            )
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"id": "case", "path": "case.eml", "label": 0})
            )
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value={"version": "test", "digest": "a" * 64},
                ),
                patch(
                    "ai_email_security.experiments.prepare_eml", wraps=prepare_eml
                ) as prepare,
                patch(
                    "ai_email_security.keras_client.analyze_with_keras",
                    side_effect=score,
                ) as keras,
                patch(
                    "ai_email_security.xgboost_client.analyze_with_xgboost",
                    side_effect=score,
                ) as xgboost,
                patch(
                    "ai_email_security.analyzer.analyze_with_model",
                    return_value={**VALID, "explanation": "PRIVATE-MARKER"},
                ) as qwen,
            ):
                folder = run_experiment(manifest, "development", configurations=configs)
            prepare.assert_called_once()
            self.assertEqual(
                [call.args[1] for call in keras.call_args_list],
                ["historical", "trained-average", "trained-conv"],
            )
            xgboost.assert_called_once()
            self.assertEqual(qwen.call_count, 2)
            self.assertEqual(set(qwen.call_args_list[0].args[0]), {"headers", "text"})
            self.assertIn("technical", qwen.call_args_list[1].kwargs)
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            row = json.loads((folder / "cases.jsonl").read_text(encoding="utf-8"))
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                info["configuration_order"], [item["id"] for item in configs]
            )
            self.assertEqual(set(summary["engines"]), set(info["configuration_order"]))
            self.assertEqual(row["results"]["keras-c"]["model"], "trained-conv")
            self.assertIsNone(row["results"]["qwen-full"]["score"])
            self.assertGreaterEqual(
                row["results"]["qwen-text"]["component_seconds"],
                row["results"]["qwen-text"]["seconds"],
            )
            self.assertIn("independent", info["system_prompts"]["roles"])
            for path in folder.iterdir():
                self.assertNotIn("PRIVATE-MARKER", path.read_text(encoding="utf-8"))
            self.assertIn(
                "configuration,engine",
                (folder / "cases.csv").read_text(encoding="utf-8"),
            )

    def test_configuration_validation_and_example(self):
        chosen = {
            "id": "fixed",
            "kind": "standalone",
            "engine": "keras",
            "input_profile": "subject_body",
            "bundle_id": "artifact",
        }
        self.assertEqual(validate_configurations([chosen]), [chosen])
        for invalid in (
            [],
            [{**chosen, "bundle_id": "current"}],
            [{**chosen, "input_profile": "existing_systems"}],
            [{**chosen, "engine": "qwen"}],
            [chosen, {**chosen, "id": "duplicate"}],
            [chosen, {**chosen, "bundle_id": "another"}],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_configurations(invalid)
        path = Path(__file__).resolve().parents[1] / "samples" / "research-config.json"
        settings = read_configurations(path)
        self.assertEqual(settings[0]["id"], "keras-a")
        self.assertEqual(len(settings), 5)

    def test_layered_and_agent_configurations_reuse_only_identical_inference(self):
        fixed = [
            {
                "id": engine,
                "kind": "standalone",
                "engine": engine,
                "input_profile": "subject_body",
                "bundle_id": f"fixed-{engine}",
            }
            for engine in ("keras", "xgboost")
        ]
        fixed.extend(
            [
                {
                    "id": "qwen-text",
                    "kind": "standalone",
                    "engine": "qwen",
                    "input_profile": "subject_body",
                },
                {
                    "id": "qwen-full",
                    "kind": "standalone",
                    "engine": "qwen",
                    "input_profile": "existing_systems",
                },
            ]
        )
        for name, bundles, profile in (
            ("no-classifiers", {}, "subject_body"),
            ("keras-only", {"keras": "fixed-keras"}, "subject_body"),
            ("xgb-only", {"xgboost": "fixed-xgboost"}, "subject_body"),
            (
                "both-text",
                {"keras": "fixed-keras", "xgboost": "fixed-xgboost"},
                "subject_body",
            ),
            (
                "layered-full",
                {"keras": "fixed-keras", "xgboost": "fixed-xgboost"},
                "existing_systems",
            ),
        ):
            fixed.append(
                {
                    "id": name,
                    "kind": "layered",
                    "input_profile": profile,
                    "bundles": bundles,
                }
            )
        fixed.append(
            {"id": "agents", "kind": "multiagent", "input_profile": "existing_systems"}
        )

        def score(mail, bundle_id):
            return VALID, {
                "model": bundle_id,
                "score": 0.6,
                "thresholds": {"low": 0.3, "high": 0.8},
            }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "case.eml").write_bytes(
                b"Subject: Meeting\nFrom: a@example.invalid\n\nPRIVATE-MARKER"
            )
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"id": "case", "path": "case.eml", "label": 0})
            )
            with (
                patch("ai_email_security.experiments.project_path", return_value=root),
                patch(
                    "ai_email_security.experiments.ollama_snapshot",
                    return_value={"version": "test", "digest": "a" * 64},
                ),
                patch(
                    "ai_email_security.experiments.prepare_eml", wraps=prepare_eml
                ) as prepare,
                patch(
                    "ai_email_security.keras_client.analyze_with_keras",
                    side_effect=score,
                ) as keras,
                patch(
                    "ai_email_security.xgboost_client.analyze_with_xgboost",
                    side_effect=score,
                ) as xgboost,
                patch(
                    "ai_email_security.analyzer.analyze_with_model",
                    return_value={**VALID, "explanation": "PRIVATE-MARKER"},
                ) as qwen,
                patch(
                    "ai_email_security.pipeline.call_model",
                    return_value={**VALID, "explanation": "PRIVATE-MARKER"},
                ) as roles,
            ):
                folder = run_experiment(
                    manifest, "demonstration", 1, configurations=fixed
                )
            prepare.assert_called_once()
            keras.assert_called_once()
            xgboost.assert_called_once()
            self.assertEqual(qwen.call_count, 2)
            self.assertEqual(
                [call.kwargs["role"] for call in roles.call_args_list],
                ["final"] * 5 + ["social", "technical", "verifier"],
            )
            row = json.loads((folder / "cases.jsonl").read_text(encoding="utf-8"))
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(info["system_prompts"]["roles"]),
                {"independent", "final", "social", "technical", "verifier"},
            )
            no_classifiers = row["results"]["no-classifiers"]
            self.assertEqual(no_classifiers["excluded_stages"], ["keras", "xgboost"])
            self.assertEqual(
                set(row["results"]["layered-full"]["stages"]),
                {"keras", "xgboost", "qwen"},
            )
            self.assertEqual(
                set(row["results"]["agents"]["stages"]), {"social", "technical"}
            )
            for name in ("layered-full", "agents"):
                item = row["results"][name]
                self.assertIsNone(item["score"])
                self.assertEqual(item["execution_status"], "completed")
                self.assertGreaterEqual(
                    item["component_seconds"], item["final_seconds"]
                )
            self.assertNotIn("PRIVATE-MARKER", json.dumps(row))
            self.assertEqual(
                set(info["output_hashes"]), {"cases.jsonl", "cases.csv", "summary.json"}
            )
