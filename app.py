import hashlib
import json

import streamlit as st

from ai_email_security.analyzer import analyze
from ai_email_security.comparison import compare
from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import InputError, read_eml
from ai_email_security.ollama_client import AnalysisError, error_details


LABELS = {
    "safe": "Bezpieczny",
    "suspicious": "Podejrzany",
    "dangerous": "Niebezpieczny",
    "low": "Niskie",
    "medium": "Średnie",
    "high": "Wysokie",
}


def requested_keras_model():
    from ai_email_security.keras_client import selected_bundle

    try:
        return selected_bundle()
    except (OSError, ValueError, KeyError, TypeError):
        return None


def render_identity(report, seconds=None):
    if report.get("model") or seconds is not None:
        identity = f"Model: {report.get('model') or 'niedostępny'}"
        if report.get("architecture"):
            identity += f" • architektura: {report['architecture']}"
        if seconds is not None:
            identity += f" • czas: {seconds:.3f} s"
        st.caption(identity)


def render_result(report, *, heading=True):
    result = report["analysis"]
    if heading:
        st.subheader(LABELS[result["verdict"]])
    else:
        st.write(LABELS[result["verdict"]])
    st.write("Ryzyko: " + LABELS[result["risk"]])
    if report.get("score") is not None and report.get("thresholds"):
        thresholds = report["thresholds"]
        st.caption(
            f"Wynik klasyfikatora {report['score']:.3f} • progi {thresholds['low']:.3f} / {thresholds['high']:.3f}"
        )
    st.text(result["explanation"])
    for item in result["evidence"]:
        st.text("• " + item)
    if heading:
        render_rules(report["rule_signals"])
    st.write("Zalecenie")
    st.text(result["recommendation"])


def render_rules(signals):
    if signals:
        st.caption(
            "Dodatkowe wskazania reguł — nie przesądzają o ataku; nie zmieniają wyniku sieci Keras."
        )
        for signal in signals:
            st.text("• " + signal)


def render_qwen_diagnostics(diagnostics):
    if not diagnostics:
        return
    with st.expander("Diagnostyka wydajności Qwen"):
        st.caption(
            "Czasy serwera i liczby tokenów pochodzą z metadanych Ollamy. Brak wartości oznacza, że nie otrzymano tej informacji."
        )
        st.json(diagnostics)


def render_keras_diagnostics(report, raw):
    diagnostics = report.get("diagnostics")
    if not diagnostics:
        return
    with st.expander("Diagnostyka modelu Keras"):
        st.write("Model:", report["model"])
        st.write(
            "Architektura:",
            report.get("architecture", diagnostics.get("architecture", "niedostępna")),
        )
        st.caption("Wynik sieci nie jest skalibrowanym prawdopodobieństwem phishingu.")
        st.json(diagnostics)
        render_rules(report["rule_signals"])
        if diagnostics.get("tokens_omitted", 0):
            st.warning(
                "Model nie przetworzył całego tekstu: część tokenów została przycięta."
            )
        if st.button(
            "Zbadaj wpływ fragmentów",
            disabled=not raw
            or not SETTINGS.get("diagnostics", {}).get("text_influence_enabled", True),
        ):
            from ai_email_security.keras_diagnostics import influence

            try:
                with st.spinner("Sprawdzanie wariantów wiadomości…"):
                    report["text_influence"] = influence(
                        read_eml(raw), report["model"], report["score"]
                    )
            except (AnalysisError, InputError, ValueError, RuntimeError) as exc:
                st.error("Diagnostyka fragmentów nie została ukończona. " + str(exc))
        if "text_influence" in report:
            sensitivity = report["text_influence"]
            st.caption(sensitivity["limitations"])
            st.dataframe(sensitivity["fragments"], hide_index=True)
            st.write("Liczba zbadanych wariantów:", sensitivity["variants_evaluated"])
            st.write("Pominięte fragmenty:", sensitivity["fragments_skipped"])
        st.caption(
            "Raport może zawierać fragmenty wiadomości. Pobierasz go świadomie na swój komputer."
        )
        st.download_button(
            "Pobierz diagnostykę JSON",
            json.dumps(
                {
                    "diagnostics": diagnostics,
                    "rule_signals": report["rule_signals"],
                    "text_influence": report.get("text_influence"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file_name="keras-diagnostics.json",
            mime="application/json",
        )


def render_comparison(report, raw):
    st.info(
        "Qwen otrzymuje treść, metadane i reguły; Keras tylko temat i treść. Wyniki nie są skalibrowanymi prawdopodobieństwami."
    )
    for column, (name, item) in zip(
        st.columns(len(report["results"])), report["results"].items()
    ):
        with column:
            st.subheader(name.capitalize())
            if item["status"] != "success":
                render_identity({"model": item["model"]}, item["seconds"])
                st.error(f"{item['error']['message']} ({item['error']['code']})")
                if name == "qwen":
                    render_qwen_diagnostics(item["error"].get("diagnostics"))
                continue
            engine_report = item["report"]
            render_identity(engine_report, item["seconds"])
            render_result(engine_report, heading=False)
            if item["truncation"]:
                st.json(item["truncation"])
            if name == "qwen":
                render_qwen_diagnostics(engine_report.get("diagnostics"))
    agreement = report["agreement"]
    st.write(
        "Zgodność werdyktów:",
        "nie można ustalić" if agreement is None else "tak" if agreement else "nie",
    )
    st.caption(
        f"Parsowanie: {report['parsing_seconds']:.3f} s • cały przebieg: {report['total_seconds']:.3f} s"
    )
    render_rules(report["rule_signals"])
    limitations = next(
        (
            item["limitations"]
            for item in report["results"].values()
            if item["status"] == "success"
        ),
        None,
    )
    if limitations:
        st.info(limitations)
    keras_report = report["results"].get("keras", {}).get("report")
    if keras_report:
        render_keras_diagnostics(keras_report, raw)
    st.download_button(
        "Pobierz porównanie JSON",
        json.dumps(report, ensure_ascii=False, indent=2),
        file_name="comparison.json",
        mime="application/json",
    )


st.set_page_config(page_title="AI Email Security", page_icon="✉️")
st.title("AI Email Security")
st.caption("Angielskie wiadomości • lokalna analiza Qwen / TensorFlow Keras")
engine = st.selectbox(
    "Silnik analizy",
    ["qwen", "keras", "compare"],
    format_func=lambda value: {
        "qwen": "Qwen (Ollama)",
        "keras": "TensorFlow / Keras",
        "compare": "Porównaj modele",
    }[value],
)
selection = requested_keras_model() if engine in ("keras", "compare") else None
if engine in ("keras", "compare"):
    st.info(
        "Historyczny model v0.2.0 wykazywał nadmierną liczbę alarmów. Jakość nowych wersji wymaga niezależnej ewaluacji."
    )
    st.caption(
        f"Wybrany artefakt Keras: {selection or 'brak dostępnego wskazania'}. Zmianę wersji można ustawić w config.toml."
    )
st.write("Wybierz wiadomość .eml. Otrzymasz ocenę zagrożeń i wskazówki po polsku.")
uploaded = st.file_uploader("Wiadomość e-mail (maks. 5 MB)", type=["eml"])
raw = uploaded.getvalue() if uploaded else None
fingerprint = hashlib.sha256(raw).hexdigest() if raw else None

if (
    st.session_state.get("fingerprint") != fingerprint
    or st.session_state.get("engine", engine) != engine
    or st.session_state.get("keras_selection", selection) != selection
):
    st.session_state.pop("report", None)
    st.session_state.pop("analysis_error", None)
st.session_state.update(
    fingerprint=fingerprint, engine=engine, keras_selection=selection
)

if st.button("Analizuj", disabled=not raw, type="primary"):
    st.session_state.pop("report", None)
    st.session_state.pop("analysis_error", None)
    try:
        with st.spinner("Trwa lokalna analiza wiadomości…"):
            st.session_state["report"] = (
                compare(raw) if engine == "compare" else analyze(raw, engine=engine)
            )
    except InputError as exc:
        st.session_state["analysis_error"] = {
            "code": "input_error",
            "message": str(exc),
        }
    except AnalysisError as exc:
        st.session_state["analysis_error"] = error_details(exc)

error = st.session_state.get("analysis_error")
if error:
    st.error(f"Analiza nie została ukończona. {error['message']} ({error['code']})")
    if engine in ("qwen", "compare"):
        render_qwen_diagnostics(error.get("diagnostics"))

report = st.session_state.get("report")
if report and engine == "compare":
    render_comparison(report, raw)
elif report:
    diagnostics = report.get("diagnostics") or {}
    render_identity(
        report, diagnostics.get("elapsed_seconds", diagnostics.get("total_seconds"))
    )
    render_result(report)
    st.info(report["limitations"])
    if engine == "keras":
        render_keras_diagnostics(report, raw)
    else:
        render_qwen_diagnostics(diagnostics)
    st.download_button(
        "Pobierz raport JSON",
        json.dumps(report, ensure_ascii=False, indent=2),
        file_name="email-report.json",
        mime="application/json",
    )

st.caption(
    "Analiza odbywa się lokalnie na komputerze. Diagnostyka Keras może zapisywać lokalne logi techniczne bez treści wiadomości. "
    "Linki i załączniki nie są otwierane. Instrukcje zawarte w mailu mogą próbować manipulować modelem; odporność nie jest gwarantowana."
)
