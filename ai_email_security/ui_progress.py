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
    "success": "zakończono",
    "limited": "z ograniczeniami",
    "unavailable": "niedostępne",
    "error": "błąd",
}
FINAL_STATES = {
    "completed": ("Analiza zakończona", "complete"),
    "limited": ("Analiza zakończona z ograniczeniami", "complete"),
    "incomplete": ("Analiza nieukończona", "error"),
}


def event_label(event):
    label = OPERATIONS[event["stage"]]
    if "case" in event:
        return f"Wiadomość {event['case'] + 1}: {label}"
    return label


def event_line(event):
    label = event_label(event)
    if event["status"] == "running":
        return label + "…"
    return f"{label} — {OUTCOMES[event['status']]} ({event['seconds']:.3f} s)"


class AnalysisProgress:
    def __init__(self):
        self.events = []
        self.box = st.status("Rozpoczynanie analizy", expanded=True, state="running")

    def __call__(self, event):
        self.events.append(dict(event))
        if event["status"] == "running":
            self.box.update(label=event_label(event) + "…")
        else:
            self.box.text(event_line(event))

    def finish(self, status):
        label, state = FINAL_STATES[status]
        self.box.update(label=label, state=state, expanded=status != "completed")


def render_saved_progress(events, status):
    if events:
        with st.expander(FINAL_STATES[status][0] + " — przebieg"):
            for event in events:
                if event["status"] != "running":
                    st.text(event_line(event))
