from time import perf_counter

import streamlit as st


OPERATIONS = {
    "batch_validation": "Sprawdzenie limitów pakietu",
    "batch_case": "Analiza wiadomości",
    "read_email": "Odczytywanie wiadomości",
    "language": "Rozpoznawanie języka",
    "attachment_extraction": "Ograniczony odczyt zawartości załącznika",
    "headers": "Analiza nagłówków",
    "authentication": "Analiza deklarowanej autentykacji",
    "urls": "Analiza struktury odnośników",
    "reputation": "Sprawdzenie reputacji domen",
    "attachments": "Analiza metadanych załączników",
    "keras": "Analiza Keras",
    "keras_load": "Wczytywanie artefaktu Keras",
    "keras_classify": "Klasyfikacja Keras",
    "xgboost": "Analiza XGBoost",
    "xgboost_load": "Wczytywanie artefaktu XGBoost",
    "xgboost_classify": "Klasyfikacja XGBoost",
    "qwen": "Niezależna analiza Qwen",
    "qwen_final": "Końcowa decyzja Qwen",
    "qwen_social": "Analiza socjotechniczna Qwen",
    "qwen_technical": "Analiza techniczna Qwen",
    "qwen_verifier": "Weryfikacja wyników specjalistów",
    "report": "Generowanie raportu",
}
OUTCOMES = {
    "running": "w toku",
    "success": "zakończono",
    "limited": "z ograniczeniami",
    "unavailable": "niedostępne",
    "error": "błąd",
}
GROUPS = {
    "language": "read_email",
    "attachment_extraction": "read_email",
    "headers": "technical_analysis",
    "authentication": "technical_analysis",
    "urls": "technical_analysis",
    "attachments": "technical_analysis",
    "keras_load": "keras",
    "keras_classify": "keras",
    "xgboost_load": "xgboost",
    "xgboost_classify": "xgboost",
}
GROUP_LABELS = {**OPERATIONS, "technical_analysis": "Analiza techniczna"}
STATUS_PRIORITY = ("error", "unavailable", "limited", "running", "success")
FINAL_STATES = {
    "completed": ("zakończono", "complete"),
    "limited": ("zakończono z ograniczeniami", "complete"),
    "incomplete": ("nie ukończono", "error"),
}
RECENT_STAGES = 5


def event_label(event):
    label = OPERATIONS.get(event["stage"], event["stage"])
    if "case" in event:
        return f"Wiadomość {event['case'] + 1}: {label}"
    return label


def compact_events(events):
    grouped = {}
    for event in events:
        stage = event["stage"]
        group = GROUPS.get(stage, stage)
        operations = grouped.setdefault((event.get("case"), group), {})
        operations[stage] = event
    rows = []
    for (case, group), operations in grouped.items():
        statuses = {event["status"] for event in operations.values()}
        state = next(status for status in STATUS_PRIORITY if status in statuses)
        completed = sum(event["status"] != "running" for event in operations.values())
        label = GROUP_LABELS.get(group, group)
        rows.append(
            {
                "Etap": f"{case + 1} · {label}" if case is not None else label,
                "Stan": OUTCOMES[state],
                "Zakończone operacje": completed,
            }
        )
    return rows


def event_rows(events):
    return [
        {
            "Operacja": event_label(event),
            "Stan": OUTCOMES[event["status"]],
            "Czas (s)": round(event["seconds"], 3)
            if event["seconds"] is not None
            else None,
        }
        for event in events
    ]


def compact_summary(events):
    finished = [
        row for row in compact_events(events) if row["Stan"] != OUTCOMES["running"]
    ]
    if not finished:
        return "Oczekiwanie na zakończenie pierwszego etapu."
    earlier = finished[:-RECENT_STAGES]
    lines = []
    if earlier:
        completed = sum(row["Stan"] == OUTCOMES["success"] for row in earlier)
        lines.append(
            f"Wcześniejsze etapy: {completed} ukończono, {len(earlier) - completed} z innym statusem."
        )
    lines.extend(
        f"• {row['Etap']} — {row['Stan']}" for row in finished[-RECENT_STAGES:]
    )
    return "\n".join(lines)


def progress_label(status, seconds=None):
    label, state = FINAL_STATES[status]
    label = f"Przebieg analizy · {label}"
    if seconds is not None:
        label += f" · {seconds:.2f} s"
    return label, state


class AnalysisProgress:
    def __init__(self):
        self.started = perf_counter()
        self.events = []
        self.box = st.status(
            "Rozpoczynanie analizy · 0.00 s", expanded=True, state="running"
        )
        self.content = self.box.empty()

    def __call__(self, event):
        self.events.append(dict(event))
        label = event_label(event)
        if event["status"] == "running":
            label += "…"
        else:
            label += f" — {OUTCOMES[event['status']]}"
        self.box.update(
            label=f"{label} · {perf_counter() - self.started:.2f} s", expanded=True
        )
        self.content.text(compact_summary(self.events), width="stretch")

    def finish(self, status):
        seconds = perf_counter() - self.started
        label, state = progress_label(status, seconds)
        self.content.dataframe(event_rows(self.events), hide_index=True, height=320)
        self.box.update(label=label, state=state, expanded=False)
        return seconds


def render_saved_progress(events, status, seconds=None):
    if events:
        label, state = progress_label(status, seconds)
        box = st.status(label, expanded=False, state=state)
        box.dataframe(event_rows(events), hide_index=True, height=320)
