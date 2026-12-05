import hashlib
import json

import streamlit as st

from ai_email_security.analyzer import ENGINES
from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import InputError
from ai_email_security.ollama_client import MODEL, error_details
from ai_email_security.reporting import report_status
from ai_email_security.reputation import NOTICE
from ai_email_security.ui_progress import AnalysisProgress, render_saved_progress
from ai_email_security.ui_results import (
    ENGINE_LABELS,
    render_error_diagnostics,
    render_report,
)
from ai_email_security.ui_workflow import (
    CONFIGURED,
    available_bundles,
    configured_bundles,
    probe_engine,
    run_batch,
    run_one,
)


VIEWS = {
    "user": "Analiza wiadomości",
    "research": "Tryb badawczy",
    "statistics": "Wyniki eksperymentów",
}
RESEARCH_TABS = {
    "compare": "Porównanie modeli",
    "layered": "Analiza warstwowa",
    "agents": "System wieloagentowy",
    "diagnostics": "Diagnostyka",
    "statistics": "Statystyki i wykresy",
}
HEALTH_COLORS = {"available": "green", "unavailable": "orange", "unchecked": "gray"}


def choose_models(engine, research, compared, configured):
    used = (
        compared
        if engine == "compare"
        else ENGINES
        if engine == "layered"
        else (engine,)
    )
    bundles, identities = {}, {}
    for model in ("keras", "xgboost"):
        if model not in used:
            continue
        current = configured[model]
        if research:
            artifacts = available_bundles(model)
            choice = st.selectbox(
                f"Artefakt {ENGINE_LABELS[model]}",
                [CONFIGURED, *artifacts],
                format_func=lambda value: "Z konfiguracji"
                if value == CONFIGURED
                else value,
                key=f"bundle-{model}",
            )
            if choice != CONFIGURED:
                bundles[model] = choice
        identities[model] = bundles.get(model, current)
        st.caption(f"{ENGINE_LABELS[model]}: {identities[model] or 'brak wskazania'}")
    return bundles, identities


def render_engine_status(identities):
    st.sidebar.subheader("Silniki analizy")
    identity = {**identities, "qwen": MODEL}
    checks = st.session_state.setdefault("engine_checks", {})
    if st.sidebar.button("Sprawdź silniki", key="check-engines", width="stretch"):
        with st.sidebar, st.spinner("Sprawdzanie dostępności…"):
            for name in ("qwen", "keras", "xgboost"):
                checks[name] = (
                    identity.get(name),
                    *probe_engine(name, identity.get(name)),
                )
    for name in ("qwen", "keras", "xgboost"):
        selected = identity.get(name)
        checked = checks.get(name)
        if checked and checked[0] == selected:
            status, description = checked[1:]
        elif selected:
            status, description = "unchecked", "Nie sprawdzono"
        else:
            status, description = "unavailable", "Brak wskazania artefaktu"
        st.sidebar.markdown(f":{HEALTH_COLORS[status]}[●] **{ENGINE_LABELS[name]}**")
        st.sidebar.caption(description)
    st.sidebar.caption("Sprawdzenie nie uruchamia analizy wiadomości.")


def analysis_settings(research, configured, engine):
    compared = tuple(ENGINES)
    with st.sidebar.expander("Ustawienia analizy", expanded=research):
        if engine == "diagnostics":
            engine = st.selectbox(
                "Silnik analizy",
                ("qwen", "keras", "xgboost"),
                format_func=ENGINE_LABELS.get,
                key="engine",
            )
        if engine == "compare":
            compared = tuple(
                st.multiselect(
                    "Porównywane silniki",
                    tuple(ENGINES),
                    default=list(ENGINES),
                    format_func=ENGINE_LABELS.get,
                    key="compared-engines",
                )
            )
        bundles, identities = choose_models(engine, research, compared, configured)
        reputation = st.checkbox(
            "Sprawdź reputację domen (Google Safe Browsing)",
            value=False,
            help=NOTICE,
            key="reputation",
        )
        if reputation:
            st.caption(NOTICE)
        diagnostics = SETTINGS.get("diagnostics", {})
        st.caption(
            "Diagnostyka Keras: "
            + ("włączona" if diagnostics.get("enabled", True) else "wyłączona")
        )
        st.caption(
            "Zapis diagnostyki: "
            + ("lokalny" if diagnostics.get("save_logs") is True else "wyłączony")
        )
    render_engine_status({**configured, **identities})
    return engine, compared, bundles, identities, reputation


def read_input():
    kind = st.radio(
        "Źródło wiadomości",
        ("eml", "pasted", "batch"),
        format_func=lambda value: {
            "eml": "Plik EML",
            "pasted": "Wklej wiadomość",
            "batch": "Wiele EML",
        }[value],
        horizontal=True,
        key="message-kind",
    )
    if kind == "eml":
        uploaded = st.file_uploader(
            "Wiadomość e-mail (maks. 5 MB)", type=["eml"], key="message-eml"
        )
        content = uploaded.getvalue() if uploaded else None
        fingerprint = hashlib.sha256(content).hexdigest() if content else None
        ready = bool(content)
    elif kind == "batch":
        limits = SETTINGS["limits"]
        st.caption(
            f"Maksymalnie {limits['batch_files']} EML, po 5 MB i łącznie {limits['batch_bytes'] // (1024 * 1024)} MB. Wiadomości analizowane są kolejno."
        )
        files = st.file_uploader(
            "Wiadomości e-mail",
            type=["eml"],
            accept_multiple_files=True,
            key="message-batch",
        )
        content = tuple(uploaded.getvalue() for uploaded in files)
        fingerprint = tuple(hashlib.sha256(raw).hexdigest() for raw in content)
        ready = bool(content)
    else:
        subject = st.text_input("Temat", key="message-subject")
        body = st.text_area("Treść wiadomości", height=150, key="message-body")
        content = (subject, body)
        ready = bool(subject.strip() or body.strip())
        fingerprint = hashlib.sha256(
            json.dumps(content, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    return kind, content, fingerprint, ready


def clear_results():
    for key in (
        "report",
        "analysis_error",
        "prepared_mail",
        "progress_events",
        "progress_status",
        "progress_seconds",
    ):
        st.session_state.pop(key, None)


def render_analysis(scope, selected_engine, configured, *, research=False):
    engine, compared, bundles, identities, reputation = analysis_settings(
        research, configured, selected_engine
    )
    result_slot = st.container()
    progress_slot = st.container()
    with st.container(border=True):
        kind, content, fingerprint, ready = read_input()
        submitted = st.button(
            "Analizuj",
            disabled=not ready or (engine == "compare" and not compared),
            type="primary",
            key="analyze",
            width="stretch",
        )

    request_key = (
        scope,
        engine,
        kind,
        fingerprint,
        tuple(identities.items()),
        compared,
        reputation,
    )
    if st.session_state.get("request_key") != request_key:
        clear_results()
    st.session_state["request_key"] = request_key

    if submitted:
        clear_results()
        with progress_slot:
            progress = AnalysisProgress()
        try:
            options = dict(
                bundles=bundles,
                compare_engines=compared,
                reputation=reputation,
                progress=progress,
            )
            if kind == "batch":
                report, error, mail = run_batch(content, engine, **options)
            else:
                report, error, mail = run_one(kind, content, engine, **options)
            st.session_state["report"] = report
            st.session_state["analysis_error"] = error
            st.session_state["prepared_mail"] = mail
        except InputError as exc:
            st.session_state["analysis_error"] = {
                "code": "input_error",
                "message": str(exc),
            }
        except Exception as exc:
            st.session_state["analysis_error"] = error_details(exc)
        finally:
            status = report_status(
                st.session_state.get("report"), st.session_state.get("analysis_error")
            )
            st.session_state["progress_events"] = progress.events
            st.session_state["progress_status"] = status
            st.session_state["progress_seconds"] = progress.finish(status)
    elif st.session_state.get("progress_events"):
        with progress_slot:
            render_saved_progress(
                st.session_state["progress_events"],
                st.session_state["progress_status"],
                st.session_state.get("progress_seconds"),
            )

    with result_slot:
        error = st.session_state.get("analysis_error")
        if error:
            st.error(
                f"Analiza nie została ukończona. {error['message']} ({error['code']})"
            )
            if research:
                render_error_diagnostics(engine, error)
        report = st.session_state.get("report")
        if report:
            render_report(
                report,
                st.session_state.get("prepared_mail"),
                "main",
                engine,
                research=research,
            )

    with st.expander("Prywatność i zakres analizy"):
        st.caption(
            "Analiza lokalna. Załączników nie uruchamiamy ani nie skanujemy pod kątem malware. "
            "Linków nie odwiedzamy. Odporność na manipulowanie instrukcjami modelu nie jest gwarantowana. "
            "Sprawdzenie reputacji domen wymaga zgody."
        )
        st.caption(
            "Raport pozostaje w bieżącej sesji; zapis pliku wymaga świadomego pobrania."
        )


def render_statistics(configured):
    from ai_email_security.ui_research import render_research

    render_engine_status(configured)
    clear_results()
    st.session_state.pop("request_key", None)
    render_research()


st.set_page_config(
    page_title="AI Email Security",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("AI Email Security")
st.caption("Lokalna analiza zagrożeń w wiadomościach • PL / EN")
mode = st.sidebar.radio(
    "Widok", tuple(VIEWS), format_func=VIEWS.get, key="workspace-view"
)
configured = configured_bundles()
if mode == "statistics":
    render_statistics(configured)
elif mode == "research":
    st.header(VIEWS[mode])
    tab = st.segmented_control(
        "Obszar badawczy",
        tuple(RESEARCH_TABS),
        format_func=RESEARCH_TABS.get,
        default="compare",
        required=True,
        key="research-tab",
        label_visibility="collapsed",
        width="stretch",
        wrap=True,
    )
    if tab == "statistics":
        render_statistics(configured)
    else:
        if tab == "agents":
            st.caption("Eksperymentalna analiza specjalistów i weryfikatora Qwen.")
        render_analysis(f"research-{tab}", tab, configured, research=True)
else:
    st.header(VIEWS[mode])
    render_analysis("user", "layered", configured)
