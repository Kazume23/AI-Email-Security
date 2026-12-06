import json
import tempfile
import unittest
from streamlit.testing.v1 import AppTest
from pathlib import Path
from unittest.mock import patch


CHART_VIEW_TIMEOUT_SECONDS = 60
SVG_EXPORT_TIMEOUT_SECONDS = 120


def start_app(*, research=False, tab="diagnostics"):
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
    ).run()
    if research:
        app.sidebar.radio(key="workspace-view").set_value("research").run()
        app.segmented_control(key="research-tab").set_value(tab).run()
    return app


class UITests(unittest.TestCase):
    def test_qwen_performance_panel_and_download(self):
        from tests.test_demo import VALID

        app = start_app(research=True)
        app.session_state["report"] = {
            "model": "qwen3:4b",
            "analysis": VALID,
            "rule_signals": [],
            "diagnostics": {
                "elapsed_seconds": 2.0,
                "generated_tokens": 12,
                "load_seconds": None,
            },
            "limitations": "Test",
        }
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("generated_tokens" in str(item.value) for item in app.json))
        self.assertTrue(app.get("download_button"))

    def test_model_selection_change_clears_previous_result(self):
        with patch(
            "ai_email_security.keras_client.selected_bundle", return_value="previous"
        ) as selected:
            app = start_app(research=True)
            app.sidebar.selectbox(key="engine").select("keras").run()
            app.session_state["report"] = {"placeholder": "old result"}
            selected.return_value = "next"
            app.run()
            self.assertFalse(app.exception)
            self.assertNotIn("report", app.session_state)

    def test_comparison_partial_failure_and_reset(self):
        from ai_email_security.comparison import compare
        from ai_email_security.ollama_client import EngineUnavailable
        from tests.test_demo import VALID

        with (
            patch(
                "ai_email_security.analyzer.analyze_with_model",
                side_effect=EngineUnavailable(),
            ),
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(
                    VALID,
                    {
                        "model": "fake",
                        "score": 0.5,
                        "thresholds": {"low": 0.2, "high": 0.8},
                    },
                ),
            ),
        ):
            report = compare(b"Subject: demo\n\nHello")
        app = start_app(research=True, tab="compare")
        app.session_state["report"] = report
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        self.assertTrue(any("Niedostępny" in item.value for item in app.markdown))
        app.selectbox(key="analysis-research-compare-detail-model").select("qwen").run()
        self.assertTrue(app.error)
        self.assertIn("Keras", [item.value for item in app.subheader])
        self.assertTrue(app.get("download_button"))
        app.segmented_control(key="research-tab").set_value("diagnostics").run()
        self.assertNotIn("report", app.session_state)

    def test_start_page(self):
        app = start_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "AI Email Security")
        self.assertEqual(app.sidebar.radio(key="workspace-view").value, "user")
        self.assertEqual(
            app.sidebar.radio(key="workspace-view").options,
            ["Analiza wiadomości", "Badania i porównania"],
        )
        self.assertFalse(app.sidebar.checkbox(key="reputation").value)
        self.assertTrue(app.button(key="analyze").disabled)

    def test_report_display(self):
        app = start_app(research=True)
        app.session_state["report"] = {
            "analysis": {
                "verdict": "dangerous",
                "risk": "high",
                "explanation": "Test analizy",
                "evidence": ["Test sygnału"],
                "recommendation": "Nie odpowiadaj.",
            },
            "rule_signals": [],
            "limitations": "Test ograniczeń",
        }
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Niebezpieczny" in item.value for item in app.header))
        self.assertIn("Test analizy", [x.value for x in app.text])

    def test_user_pasted_analysis_retains_partial_results_and_clears_on_edit(self):
        from ai_email_security.ollama_client import EngineUnavailable
        from tests.test_demo import VALID

        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "keras"}),
            ),
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                side_effect=EngineUnavailable(code="xgboost_model_unavailable"),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID),
            patch("ai_email_security.pipeline.call_model", return_value=VALID),
        ):
            app = start_app()
            app.radio(key="message-kind").set_value("pasted").run()
            app.text_input[0].set_value("Meeting").run()
            app.text_area[0].set_value("We meet tomorrow.").run()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            report = app.session_state["report"]
            self.assertEqual(report["schema_version"], "layered-v1")
            self.assertEqual(report["status"], "limited")
            self.assertEqual(report["final"]["verdict"], VALID["verdict"])
            self.assertIn("xgboost", report["missing_stages"])
            self.assertTrue(app.warning)
            self.assertTrue(app.get("download_button"))
            events = app.session_state["progress_events"]
            steps = [(event["stage"], event["status"]) for event in events]
            self.assertIn(("read_email", "running"), steps)
            self.assertIn(("xgboost", "unavailable"), steps)
            self.assertIn(("qwen_final", "success"), steps)
            self.assertEqual(steps[-1], ("report", "success"))
            self.assertEqual(app.session_state["progress_status"], "limited")
            self.assertNotIn("We meet tomorrow", json.dumps(events))
            app.text_area[0].set_value("Edited.").run()
            self.assertNotIn("report", app.session_state)
            self.assertNotIn("prepared_mail", app.session_state)
            self.assertNotIn("progress_events", app.session_state)

    def test_research_explicit_bundle_and_uploaded_message(self):
        from ai_email_security.eml_reader import read_eml
        from tests.test_demo import VALID

        with (
            patch(
                "ai_email_security.ui_workflow.available_bundles",
                return_value=["test-bundle"],
            ),
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(
                    VALID,
                    {
                        "model": "test-bundle",
                        "score": 0.6,
                        "thresholds": {"low": 0.3, "high": 0.8},
                        "model_sha256": "a" * 64,
                    },
                ),
            ) as model,
            patch("ai_email_security.pipeline.read_eml", wraps=read_eml) as parser,
            patch(
                "ai_email_security.keras_diagnostics.influence",
                return_value={
                    "limitations": "Test",
                    "fragments": [],
                    "variants_evaluated": 0,
                    "fragments_skipped": 0,
                },
            ) as influence,
        ):
            app = start_app(research=True)
            app.sidebar.selectbox(key="engine").select("keras").run()
            app.sidebar.selectbox(key="bundle-keras").select("test-bundle").run()
            app.file_uploader[0].set_value(
                (
                    "meeting.eml",
                    b"Subject: Meeting\n\nWe meet tomorrow.",
                    "message/rfc822",
                )
            ).run()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["report"]["model"], "test-bundle")
            self.assertEqual(model.call_args.args[1], "test-bundle")
            button = next(
                item for item in app.button if item.label == "Zbadaj wpływ fragmentów"
            )
            self.assertFalse(button.disabled)
            button.click().run()
            self.assertFalse(app.exception)
            influence.assert_called_once()
            self.assertEqual(influence.call_args.args[1:], ("test-bundle", 0.6))
            self.assertEqual(influence.call_args.kwargs["expected_hash"], "a" * 64)
            parser.assert_called_once()
            app.sidebar.checkbox(key="reputation").set_value(True).run()
            self.assertNotIn("report", app.session_state)

    def test_bad_input_displays_actual_failed_stage(self):
        with patch("ai_email_security.pipeline.run_engine") as engine:
            app = start_app()
            app.file_uploader[0].set_value(
                ("invalid.eml", b"no headers", "message/rfc822")
            ).run()
            app.button(key="analyze").click().run()
        self.assertFalse(app.exception)
        engine.assert_not_called()
        self.assertEqual(app.session_state["progress_status"], "incomplete")
        self.assertEqual(
            app.session_state["progress_events"][-1]["stage"], "read_email"
        )
        self.assertEqual(app.session_state["progress_events"][-1]["status"], "error")
        self.assertTrue(app.error)

    def test_research_agents_show_separate_roles(self):
        from tests.test_demo import VALID

        with patch(
            "ai_email_security.pipeline.call_model", return_value=VALID
        ) as model:
            app = start_app(research=True, tab="agents")
            app.file_uploader[0].set_value(
                (
                    "meeting.eml",
                    b"Subject: Meeting\n\nWe meet tomorrow.",
                    "message/rfc822",
                )
            ).run()
            app.button(key="analyze").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(model.call_count, 3)
        self.assertEqual(app.session_state["report"]["schema_version"], "multiagent-v1")
        self.assertIn("Agent socjotechniczny", [item.value for item in app.subheader])
        self.assertTrue(app.get("download_button"))

    def test_batch_user_flow_keeps_valid_reports_and_isolates_bad_input(self):
        from ai_email_security.ollama_client import EngineUnavailable
        from tests.test_demo import VALID

        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "keras"}),
            ) as keras,
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                side_effect=EngineUnavailable(code="xgboost_model_unavailable"),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID),
            patch("ai_email_security.pipeline.call_model", return_value=VALID) as final,
        ):
            app = start_app()
            app.radio(key="message-kind").set_value("batch").run()
            self.assertTrue(app.file_uploader[0].accept_multiple_files)
            app.file_uploader[0].set_value(
                [
                    (
                        "private-first.eml",
                        b"Subject: Meeting\n\nWe meet tomorrow.",
                        "message/rfc822",
                    ),
                    ("invalid.eml", b"no headers", "message/rfc822"),
                    (
                        "private-last.eml",
                        b"Subject: Agenda\n\nHere is the agenda.",
                        "message/rfc822",
                    ),
                ]
            ).run()
            app.button(key="analyze").click().run()
        self.assertFalse(app.exception)
        report = app.session_state["report"]
        self.assertEqual(report["schema_version"], "batch-v1")
        self.assertEqual(report["status"], "limited")
        self.assertEqual(report["statuses"], {"limited": 2, "rejected": 1})
        self.assertEqual(keras.call_count, 2)
        self.assertEqual(final.call_count, 2)
        self.assertEqual(set(app.session_state["prepared_mail"]), {0, 2})
        self.assertNotIn("private-first.eml", json.dumps(report))
        events = app.session_state["progress_events"]
        case_results = [
            (event["case"], event["status"])
            for event in events
            if event["stage"] == "batch_case" and event["status"] != "running"
        ]
        self.assertEqual(case_results, [(0, "limited"), (1, "error"), (2, "limited")])
        self.assertTrue(
            any("zbiorczy" in item.proto.label for item in app.get("download_button"))
        )
        app.selectbox(key="analysis-user-case").select(1).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        app.sidebar.radio(key="workspace-view").set_value("research").run()
        app.segmented_control(key="research-tab").set_value("statistics").run()
        app.sidebar.radio(key="workspace-view").set_value("user").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="analysis-user-case").value, 1)
        self.assertEqual(app.session_state["report"], report)
        clear_button = next(
            (button for button in app.button if button.key == "clear-saved-upload"),
            None,
        )
        if clear_button is not None:
            clear_button.click().run()
        else:
            app.file_uploader[0].clear().run()
        self.assertNotIn("report", app.session_state)

    def test_research_statistics_view_reads_existing_report_without_inference(self):
        from ai_email_security.experiment_charts import svg_bytes
        from ai_email_security.research_reports import load_experiment
        from tests.test_visualizations import fixture_report

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "experiments").mkdir()
            folder = fixture_report(root / "experiments" / "fixture")
            with (
                patch("ai_email_security.ui_research.project_path", return_value=root),
                patch(
                    "ai_email_security.ui_research.load_experiment",
                    wraps=load_experiment,
                ) as load,
                patch(
                    "ai_email_security.ui_research.svg_bytes", wraps=svg_bytes
                ) as svg,
                patch("ai_email_security.pipeline.run_engine") as model,
            ):
                app = start_app(research=True)
                app.session_state["report"] = {"placeholder": "old"}
                app.segmented_control(key="research-tab").set_value("statistics").run()
                self.assertFalse(app.exception)
                self.assertNotIn("report", app.session_state)
                self.assertTrue(
                    any("Demonstracja" in item.value for item in app.warning)
                )
                self.assertTrue(app.dataframe)
                self.assertIn("F1", app.dataframe[0].value.columns)
                self.assertNotIn("brier_score", app.dataframe[0].value.columns)
                self.assertIn("brier_score", app.dataframe[1].value.columns)
                self.assertTrue(app.get("download_button"))
                self.assertTrue(
                    any("Brier score" in item.value for item in app.caption)
                )
                app.segmented_control(key="experiment-view").set_value("cases").run()
                self.assertFalse(app.exception)
                self.assertEqual(
                    list(app.dataframe[0].value.columns),
                    ["ID", "Etykieta", "Werdykt", "Status", "Poprawna", "Czas (s)"],
                )
                self.assertTrue(
                    any("component_seconds" in str(item.value) for item in app.json)
                )
                app.segmented_control(key="experiment-view").set_value("groups").run()
                self.assertFalse(app.exception)
                app.segmented_control(key="experiment-view").set_value("charts").run(
                    timeout=CHART_VIEW_TIMEOUT_SECONDS
                )
                chart = next(item for item in app.selectbox if item.label == "Wykres")
                chart.select("precision_recall").run(timeout=CHART_VIEW_TIMEOUT_SECONDS)
                self.assertFalse(app.exception)
                chart = next(item for item in app.selectbox if item.label == "Wykres")
                chart.select("calibration").run(timeout=CHART_VIEW_TIMEOUT_SECONDS)
                self.assertFalse(app.exception)
                load.assert_called_once()
                svg.assert_not_called()
                app.button(key="prepare-svg-calibration").click().run(
                    timeout=SVG_EXPORT_TIMEOUT_SECONDS
                )
                self.assertFalse(app.exception)
                self.assertTrue(
                    any(
                        item.proto.label == "Pobierz wykres SVG"
                        for item in app.get("download_button")
                    )
                )
                svg.assert_called_once()
                app.run()
                svg.assert_called_once()
                button = next(
                    item
                    for item in app.button
                    if item.label == "Zapisz wszystkie wykresy i tabele lokalnie"
                )
                button.click().run(timeout=SVG_EXPORT_TIMEOUT_SECONDS)
                self.assertFalse(app.exception)
                self.assertTrue(app.success)
                self.assertTrue(
                    list((folder / "visualizations").glob("*/visualizations.json"))
                )
            model.assert_not_called()

    def test_research_statistics_without_reports_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "ai_email_security.ui_research.project_path",
                return_value=Path(temporary),
            ):
                app = start_app(research=True)
                app.segmented_control(key="research-tab").set_value("statistics").run()
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("Brak zapisanych raportów" in item.value for item in app.info)
                )
                self.assertFalse(app.get("download_button"))


if __name__ == "__main__":
    unittest.main()
