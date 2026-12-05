import json
import unittest
from unittest.mock import patch

from ai_email_security.ollama_client import EngineUnavailable
from ai_email_security.ui_results import artifact_note, preview_text
from ai_email_security.ui_workflow import probe_engine
from tests.test_ui import start_app


SAFE = {
    "verdict": "safe",
    "risk": "low",
    "explanation": "The message contains an ordinary meeting announcement and does not request any unusual action.",
    "evidence": ["A regular meeting announcement."],
    "recommendation": "Review the message using your usual procedures.",
    "categories": [],
    "limitations": ["Only the available message text was examined."],
}


def start_pasted():
    app = start_app()
    app.radio(key="message-kind").set_value("pasted").run()
    app.text_input(key="message-subject").set_value("Meeting").run()
    app.text_area(key="message-body").set_value(
        "Our weekly meeting will start tomorrow morning."
    ).run()
    return app


class DashboardTests(unittest.TestCase):
    def test_primary_view_has_only_two_navigation_options_and_closed_settings(self):
        app = start_app()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.sidebar.radio(key="workspace-view").options,
            ["Analiza wiadomości", "Badania i porównania"],
        )
        self.assertEqual([item.label for item in app.expander], ["Ustawienia"])
        self.assertFalse(app.expander[0].proto.expanded)
        self.assertTrue(app.button(key="analyze").disabled)

    def test_preview_is_bounded_and_does_not_replace_original(self):
        original = (
            "A routine meeting announcement with the schedule for tomorrow. " * 20
        )
        preview, shortened = preview_text(original, 100)
        self.assertTrue(shortened)
        self.assertLessEqual(len(preview), 100)
        self.assertTrue(preview.endswith("…"))
        self.assertGreater(len(original), len(preview))

    def test_model_provenance_badges(self):
        self.assertEqual(
            artifact_note({"research_profile": "historical"}), "Model historyczny"
        )
        self.assertIn(
            "development_only",
            artifact_note({"research_profile": "development_bilingual"}),
        )
        self.assertIsNone(artifact_note({"model": "qwen"}))

    def test_availability_requires_real_probe(self):
        with patch(
            "ai_email_security.ollama_client.ollama_snapshot",
            return_value={"model_present": None},
        ):
            self.assertNotEqual(probe_engine("qwen")[0], "available")
        with patch(
            "ai_email_security.ollama_client.ollama_snapshot",
            return_value={"model_present": True},
        ):
            self.assertEqual(probe_engine("qwen")[0], "available")
        with patch(
            "ai_email_security.keras_client.load_bundle",
            side_effect=EngineUnavailable(),
        ) as load:
            self.assertEqual(probe_engine("keras", "fixture")[0], "unavailable")
            load.assert_called_once_with("fixture")
        self.assertEqual(probe_engine("xgboost", None)[0], "unavailable")

    def test_sidebar_check_is_explicit_and_never_classifies(self):
        with (
            patch(
                "ai_email_security.ui_workflow.probe_engine",
                return_value=("unavailable", "Test niedostępności"),
            ) as probe,
            patch("ai_email_security.pipeline.run_engine") as model,
        ):
            app = start_app()
            probe.assert_not_called()
            app.sidebar.button(key="check-engines").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(probe.call_count, 3)
            model.assert_not_called()
            self.assertTrue(
                any("Test niedostępności" in item.value for item in app.sidebar.caption)
            )

    def test_successful_dashboard_keeps_verdict_and_full_details(self):
        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(
                    SAFE,
                    {
                        "model": "fixture-keras",
                        "research_profile": "historical",
                        "score": 0.1,
                        "thresholds": {"low": 0.3, "high": 0.7},
                    },
                ),
            ),
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                return_value=(
                    SAFE,
                    {
                        "model": "fixture-xgb",
                        "research_profile": "development_bilingual",
                        "score": 0.2,
                        "thresholds": {"low": 0.3, "high": 0.7},
                    },
                ),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=SAFE),
            patch("ai_email_security.pipeline.call_model", return_value=SAFE) as final,
            patch(
                "ai_email_security.ui_results.detect_language",
                return_value={"code": "en", "detected": ["en"]},
            ) as language,
        ):
            app = start_pasted()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            report = app.session_state["report"]
            original = json.dumps(report, ensure_ascii=False, sort_keys=True)
            self.assertEqual(report["final"]["verdict"], "safe")
            self.assertEqual(report["status"], "completed")
            self.assertTrue(
                any("Nie wykryto zagrożeń" in item.value for item in app.header)
            )
            self.assertTrue(any("po angielsku" in item.value for item in app.caption))
            self.assertTrue(
                any("Model historyczny" in item.value for item in app.caption)
            )
            self.assertTrue(
                any("development_only" in item.value for item in app.caption)
            )
            sections = {item.label: item.proto.expanded for item in app.expander}
            expected = {
                "Ustawienia",
                "Szczegóły modeli",
                "Szczegóły analizy technicznej",
                "Diagnostyka",
                "Surowy JSON",
                "Ograniczenia analizy",
            }
            self.assertEqual(set(sections), expected)
            for name in expected:
                self.assertIn(name, sections)
                self.assertFalse(sections[name])
            self.assertIn("• " + SAFE["evidence"][0], [item.value for item in app.text])
            status = app.status[0]
            self.assertFalse(status.proto.expanded)
            self.assertIn("Przebieg analizy · zakończono", status.label)
            self.assertGreaterEqual(app.session_state["progress_seconds"], 0)
            self.assertTrue(
                all(item.proto.ignore_rerun for item in app.get("download_button"))
            )
            app.run()
            self.assertEqual(
                json.dumps(
                    app.session_state["report"], ensure_ascii=False, sort_keys=True
                ),
                original,
            )
            final.assert_called_once()
            language.assert_called_once()

    def test_missing_final_decision_does_not_invent_verdict(self):
        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(SAFE, {"model": "fixture-keras"}),
            ),
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                side_effect=EngineUnavailable(),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=SAFE),
            patch(
                "ai_email_security.pipeline.call_model", side_effect=EngineUnavailable()
            ),
        ):
            app = start_pasted()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            report = app.session_state["report"]
            self.assertEqual(report["status"], "incomplete")
            self.assertIsNone(report["final"]["verdict"])
            self.assertEqual(report["results"]["keras"]["status"], "success")
            self.assertTrue(
                any(item.value == "Brak końcowego werdyktu" for item in app.header)
            )
            self.assertFalse(app.status[0].proto.expanded)
            self.assertTrue(app.error)

    def test_partial_dashboard_has_one_warning_and_preserves_full_explanation(self):
        result = {
            **SAFE,
            "explanation": (
                "A routine message about a scheduled internal meeting. " * 25
            ).strip(),
        }
        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(SAFE, {"model": "fixture-keras"}),
            ) as keras,
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                side_effect=EngineUnavailable(code="xgboost_model_unavailable"),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=SAFE),
            patch(
                "ai_email_security.pipeline.call_model", return_value=result
            ) as final,
        ):
            app = start_pasted()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            report = app.session_state["report"]
            original = json.dumps(report, ensure_ascii=False, sort_keys=True)
            self.assertEqual(report["status"], "limited")
            self.assertEqual(
                report["final"]["report"]["analysis"]["explanation"],
                result["explanation"],
            )
            self.assertEqual(len(app.warning), 1)
            self.assertIn("XGBoost", app.warning[0].value)
            self.assertFalse(app.error)
            self.assertTrue(any("Niedostępny" in item.value for item in app.markdown))
            self.assertTrue(any(item.value.endswith("…") for item in app.text))
            self.assertIn(result["explanation"], [item.value for item in app.text])
            app.selectbox(key="analysis-user-detail-model").select("xgboost").run()
            self.assertTrue(app.error)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.warning), 1)
            self.assertEqual(
                json.dumps(
                    app.session_state["report"], ensure_ascii=False, sort_keys=True
                ),
                original,
            )
            keras.assert_called_once()
            final.assert_called_once()
