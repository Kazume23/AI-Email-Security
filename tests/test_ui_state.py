import unittest
from unittest.mock import patch

from ai_email_security.ui_workflow import activate_analysis, suspend_analysis
from tests.test_demo import VALID
from tests.test_ui import start_app


class SessionStateTests(unittest.TestCase):
    def test_scoped_results_restore_and_invalidate_on_real_change(self):
        state = {}
        activate_analysis(state, "user", ("user", "a"), ("eml", "abc"))
        state["report"] = {"id": "first"}
        state["analysis-user-detail-model"] = "keras"
        state["analysis-user-case"] = 1
        activate_analysis(state, "research", ("research", "a"), ("eml", "abc"))
        self.assertNotIn("report", state)
        state["report"] = {"id": "second"}
        state["analysis-research-detail-model"] = "qwen"
        suspend_analysis(state)
        self.assertNotIn("report", state)
        activate_analysis(state, "user", ("user", "a"), ("eml", "abc"))
        self.assertEqual(state["report"]["id"], "first")
        self.assertEqual(state["analysis-user-case"], 1)
        self.assertEqual(state["analysis-user-detail-model"], "keras")
        activate_analysis(state, "user", ("user", "new-model"), ("eml", "abc"))
        self.assertNotIn("report", state)
        self.assertNotIn("analysis-user-case", state)
        self.assertNotIn("analysis-user-detail-model", state)
        self.assertEqual(state["analysis-research-detail-model"], "qwen")
        activate_analysis(state, "research", ("research", "a"), ("eml", "changed"))
        self.assertNotIn("report", state)
        self.assertEqual(state.get("analysis_cache"), {})
        self.assertNotIn("analysis-research-detail-model", state)

    def test_pasted_analysis_survives_view_switch_without_inference(self):
        with (
            patch(
                "ai_email_security.keras_client.analyze_with_keras",
                return_value=(VALID, {"model": "fixture-keras"}),
            ) as keras,
            patch(
                "ai_email_security.xgboost_client.analyze_with_xgboost",
                return_value=(VALID, {"model": "fixture-xgb"}),
            ),
            patch("ai_email_security.analyzer.analyze_with_model", return_value=VALID),
            patch("ai_email_security.pipeline.call_model", return_value=VALID) as final,
        ):
            app = start_app()
            app.radio(key="message-kind").set_value("pasted").run()
            app.text_input(key="message-subject").set_value("Meeting").run()
            app.text_area(key="message-body").set_value(
                "The meeting starts tomorrow."
            ).run()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            original = app.session_state["report"]["analysis_id"]
            app.selectbox(key="analysis-user-detail-model").select("keras").run()
            app.segmented_control(key="analysis-user-detail-technical").set_value(
                "rules"
            ).run()
            app.selectbox(key="analysis-user-detail-diagnostics").select("qwen").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["report"]["analysis_id"], original)
            app.sidebar.radio(key="workspace-view").set_value("research").run()
            app.segmented_control(key="research-tab").set_value("statistics").run()
            self.assertNotIn("report", app.session_state)
            app.sidebar.radio(key="workspace-view").set_value("user").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["report"]["analysis_id"], original)
            self.assertEqual(
                app.selectbox(key="analysis-user-detail-model").value, "keras"
            )
            self.assertEqual(
                app.segmented_control(key="analysis-user-detail-technical").value,
                "rules",
            )
            self.assertEqual(
                app.selectbox(key="analysis-user-detail-diagnostics").value, "qwen"
            )
            self.assertEqual(
                app.text_area(key="message-body").value, "The meeting starts tomorrow."
            )
            self.assertEqual(keras.call_count, 1)
            self.assertEqual(final.call_count, 1)
            app.text_area(key="message-body").set_value("Meeting changed.").run()
            self.assertNotIn("report", app.session_state)
            self.assertEqual(app.session_state["analysis_cache"], {})
            self.assertNotIn("analysis-user-detail-model", app.session_state)
            self.assertNotIn("analysis-user-detail-technical", app.session_state)
            self.assertNotIn("analysis-user-detail-diagnostics", app.session_state)

    def test_uploaded_message_survives_hidden_widgets_and_can_be_removed(self):
        with patch(
            "ai_email_security.keras_client.analyze_with_keras",
            return_value=(VALID, {"model": "fixture-keras"}),
        ) as keras:
            app = start_app(research=True)
            app.sidebar.selectbox(key="engine").select("keras").run()
            app.file_uploader[0].set_value(
                (
                    "meeting.eml",
                    b"Subject: Meeting\n\nWe meet tomorrow.",
                    "message/rfc822",
                )
            ).run()
            app.button(key="analyze").click().run()
            self.assertFalse(app.exception)
            original = app.session_state["report"]
            app.segmented_control(key="research-tab").set_value("statistics").run()
            app.segmented_control(key="research-tab").set_value("diagnostics").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["report"], original)
            self.assertEqual(keras.call_count, 1)
            self.assertFalse(app.button(key="analyze").disabled)
            clear_button = next(
                (
                    button
                    for button in app.button
                    if button.label == "Usuń zachowany wybór"
                ),
                None,
            )
            if clear_button is not None:
                clear_button.click().run()
            else:
                app.file_uploader[0].clear().run()
            self.assertNotIn("report", app.session_state)
            self.assertTrue(app.button(key="analyze").disabled)
