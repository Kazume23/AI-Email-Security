import unittest
from unittest.mock import patch

from ai_email_security.ui_progress import (
    AnalysisProgress,
    compact_events,
    event_rows,
    progress_label,
)


def event(stage, status, seconds=None, case=None):
    value = {"stage": stage, "status": status, "seconds": seconds}
    if case is not None:
        value["case"] = case
    return value


class ProgressPresentationTests(unittest.TestCase):
    def test_running_status_remains_open_then_collapses(self):
        with patch("ai_email_security.ui_progress.st.status") as status:
            progress = AnalysisProgress()
            progress(event("keras", "running"))
            status.return_value.update.assert_called_with(
                label="Analiza Keras…", expanded=True
            )
            progress(event("keras", "error", 0.1))
            seconds = progress.finish("incomplete")
            self.assertGreaterEqual(seconds, 0)
            self.assertFalse(status.return_value.update.call_args.kwargs["expanded"])
            self.assertEqual(
                status.return_value.update.call_args.kwargs["state"], "error"
            )

    def test_substeps_are_grouped_without_erasing_errors(self):
        events = [
            event("keras", "running"),
            event("keras_load", "running"),
            event("keras_load", "success", 0.1),
            event("keras_classify", "running"),
            event("keras_classify", "error", 0.2),
            event("keras", "error", 0.3),
            event("qwen", "success", 1.0),
        ]
        rows = compact_events(events)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["Stan"], "błąd")
        self.assertEqual(rows[0]["Zakończone operacje"], 3)
        self.assertEqual(len(event_rows(events)), len(events))
        self.assertIsNone(event_rows(events)[0]["Czas (s)"])
        self.assertEqual(event_rows(events)[-1]["Czas (s)"], 1.0)

    def test_batch_groups_and_final_duration_remain_distinct(self):
        rows = compact_events(
            [
                event("keras", "success", 0.2, case=0),
                event("keras", "unavailable", 0.05, case=1),
            ]
        )
        self.assertEqual([row["Stan"] for row in rows], ["zakończono", "niedostępne"])
        self.assertTrue(rows[0]["Etap"].startswith("1 ·"))
        self.assertTrue(rows[1]["Etap"].startswith("2 ·"))
        self.assertEqual(
            progress_label("incomplete", 2.45),
            ("Analiza nieukończona · 2.45 s", "error"),
        )
