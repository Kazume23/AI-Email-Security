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
    RESULT_CARD_STYLE,
    artifact_note,
    render_error_diagnostics,
    render_report,
)
from ai_email_security.ui_workflow import (
    CONFIGURED,
    DETAIL_WIDGET_PREFIX,
    activate_analysis,
    available_bundles,
    bundle_metadata,
    clear_analysis,
    clear_detail_selection,
    configured_bundles,
    probe_engine,
    run_batch,
    run_one,
    suspend_analysis,
    update_engine_checks,
)


VIEWS = {
    "user": "Analiza wiadomości",
    "research": "Badania i porównania",
}
RESEARCH_TABS = {
    "compare": "Porównanie modeli",
    "layered": "Analiza warstwowa",
    "agents": "System wieloagentowy",
    "diagnostics": "Diagnostyka",
    "statistics": "Eksperymenty i wykresy",
}
HEALTH_COLORS = {"available": "green", "unavailable": "orange", "unchecked": "gray"}
HEALTH_LABELS = {
    "available": "Dostępny",
    "unavailable": "Niedostępny",
    "unchecked": "Nie sprawdzono",
}
HEALTH_NAMES = {"qwen": "Qwen", "keras": "Keras", "xgboost": "XGBoost"}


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
            labels = {
                value: f"{value} · {note}"
                if (note := artifact_note(bundle_metadata(model, value)))
                else value
                for value in artifacts
            }
            choice = st.selectbox(
                f"Artefakt {ENGINE_LABELS[model]}",
                [CONFIGURED, *artifacts],
                format_func=lambda value, labels=labels: "Z konfiguracji"
                if value == CONFIGURED
                else labels.get(value, value),
                key=f"bundle-{model}",
                persist_state="session",
            )
            if choice != CONFIGURED:
                bundles[model] = choice
        identities[model] = bundles.get(model, current)
        st.caption(f"{ENGINE_LABELS[model]}: {identities[model] or 'brak wskazania'}")
        if note := artifact_note(bundle_metadata(model, identities[model])):
            st.caption(note)
    return bundles, identities


def render_engine_status(identities):
    st.markdown("**Dostępność silników**")
    identity = {**identities, "qwen": MODEL}
    checks = st.session_state.setdefault("engine_checks", {})
    if st.button("Sprawdź silniki", key="check-engines", width="stretch"):
        with st.spinner("Sprawdzanie…"):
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
        st.markdown(
            f":{HEALTH_COLORS[status]}[●] {HEALTH_NAMES[name]} — {HEALTH_LABELS[status]}"
        )
        if checked and checked[0] == selected:
            st.caption(description)
    st.caption("Ostatni wynik sprawdzenia lub analizy.")


def render_privacy_notice():
    st.caption(
        "Lokalnie. Nie uruchamiamy załączników, nie skanujemy malware ani nie odwiedzamy linków. Reputacja tylko po zgodzie. Zapis raportu po pobraniu; odporność na manipulowanie modelem nie jest gwarantowana."
    )


def analysis_settings(research, configured, engine):
    compared = tuple(ENGINES)
    with st.sidebar.expander("Ustawienia"):
        if engine == "diagnostics":
            engine = st.selectbox(
                "Silnik analizy",
                ("qwen", "keras", "xgboost"),
                format_func=ENGINE_LABELS.get,
                key="engine",
                persist_state="session",
            )
        if engine == "compare":
            compared = tuple(
                st.multiselect(
                    "Porównywane silniki",
                    tuple(ENGINES),
                    default=list(ENGINES),
                    format_func=ENGINE_LABELS.get,
                    key="compared-engines",
                    persist_state="session",
                )
            )
        bundles, identities = choose_models(engine, research, compared, configured)
        reputation = st.checkbox(
            "Sprawdź reputację domen (Google Safe Browsing)",
            value=False,
            help=NOTICE,
            key="reputation",
            persist_state="session",
        )
        if reputation:
            st.caption(NOTICE)
        diagnostics = SETTINGS.get("diagnostics", {})
        st.caption(
            "Diagnostyka Keras: "
            + ("wł." if diagnostics.get("enabled", True) else "wył.")
            + " · zapis: "
            + ("lokalny" if diagnostics.get("save_logs") is True else "wył.")
        )
        status_slot = st.container()
        render_privacy_notice()
    return engine, compared, bundles, identities, reputation, status_slot


def uploaded_content(kind, value):
    if kind == "eml":
        return value.getvalue() if value else None
    return tuple(file.getvalue() for file in (value or ()))


def remember_upload(kind, content):
    limits = SETTINGS["limits"]
    files = (content,) if kind == "eml" else content
    if content and (
        len(files) <= limits["batch_files"]
        and all(0 < len(raw) <= limits["file_bytes"] for raw in files)
        and sum(map(len, files)) <= limits["batch_bytes"]
    ):
        st.session_state["upload_draft"] = (kind, content)
    else:
        st.session_state.pop("upload_draft", None)


def upload_changed(kind, widget_key):
    remember_upload(kind, uploaded_content(kind, st.session_state.get(widget_key)))


def clear_saved_upload():
    st.session_state.pop("upload_draft", None)


def read_upload(kind, label):
    key = f"message-{kind}"
    value = st.file_uploader(
        label,
        type=["eml"],
        key=key,
        accept_multiple_files=kind == "batch",
        on_change=upload_changed,
        args=(kind, key),
    )
    if value:
        content = uploaded_content(kind, value)
        remember_upload(kind, content)
        return content
    saved = st.session_state.get("upload_draft")
    if saved and saved[0] == kind:
        st.caption("Poprzedni wybór wiadomości zachowano w tej sesji.")
        st.button(
            "Usuń zachowany wybór",
            key="clear-saved-upload",
            on_click=clear_saved_upload,
        )
        return saved[1]
    return None if kind == "eml" else ()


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
        persist_state="session",
    )
    previous_kind = st.session_state.get("input_kind")
    if previous_kind is not None and previous_kind != kind:
        for key in ("upload_draft", "message-subject", "message-body"):
            st.session_state.pop(key, None)
    st.session_state["input_kind"] = kind
    if kind == "eml":
        content = read_upload(kind, "Wiadomość e-mail (maks. 5 MB)")
        fingerprint = hashlib.sha256(content).hexdigest() if content else None
        ready = bool(content)
    elif kind == "batch":
        limits = SETTINGS["limits"]
        st.caption(
            f"Do {limits['batch_files']} EML · 5 MB/plik · {limits['batch_bytes'] // (1024 * 1024)} MB łącznie."
        )
        content = read_upload(kind, "Wiadomości e-mail")
        fingerprint = tuple(hashlib.sha256(raw).hexdigest() for raw in content)
        ready = bool(content)
    else:
        subject = st.text_input("Temat", key="message-subject", persist_state="session")
        body = st.text_area(
            "Treść wiadomości", height=150, key="message-body", persist_state="session"
        )
        content = (subject, body)
        ready = bool(subject.strip() or body.strip())
        fingerprint = hashlib.sha256(
            json.dumps(content, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    return kind, content, fingerprint, ready


def render_analysis(scope, selected_engine, configured, *, research=False):
    engine, compared, bundles, identities, reputation, status_slot = analysis_settings(
        research, configured, selected_engine
    )
    result_slot = st.container()
    progress_slot = st.container()
    details_slot = st.container()
    with st.container(border=True):
        kind, content, fingerprint, ready = read_input()
        submitted = st.button(
            "Analizuj",
            disabled=not ready or (engine == "compare" and not compared),
            type="primary",
            key="analyze",
            width=180,
        )

    message_key = (kind, fingerprint)
    request_key = (
        scope,
        engine,
        kind,
        fingerprint,
        tuple(identities.items()),
        compared,
        reputation,
        MODEL,
    )
    activate_analysis(st.session_state, scope, request_key, message_key)

    if submitted:
        clear_analysis(st.session_state)
        clear_detail_selection(st.session_state, scope)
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
            update_engine_checks(
                st.session_state.setdefault("engine_checks", {}),
                {**configured, **identities, "qwen": MODEL},
                st.session_state.get("report"),
                engine,
                st.session_state.get("analysis_error"),
            )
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
                error["message"]
                if error.get("code") == "input_error"
                else "Analiza nieukończona. Szczegóły w diagnostyce."
            )
            with details_slot:
                render_error_diagnostics(engine, error)
        report = st.session_state.get("report")
        if report:
            render_report(
                report,
                st.session_state.get("prepared_mail"),
                f"{DETAIL_WIDGET_PREFIX}{scope}",
                engine,
                research=research,
                details=details_slot,
            )
    with status_slot:
        render_engine_status({**configured, **identities})


def render_experiments(configured):
    from ai_email_security.ui_research import render_research

    with st.sidebar.expander("Ustawienia"):
        render_engine_status(configured)
        render_privacy_notice()
    suspend_analysis(st.session_state)
    render_research()


st.set_page_config(
    page_title="AI Email Security",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(RESULT_CARD_STYLE)
st.title("AI Email Security")
st.caption("Lokalna analiza zagrożeń w wiadomościach • PL / EN")
if st.session_state.get("workspace-view") == "statistics":
    st.session_state["workspace-view"] = "research"
    st.session_state["research-tab"] = "statistics"
mode = st.sidebar.radio(
    "Widok",
    tuple(VIEWS),
    format_func=VIEWS.get,
    key="workspace-view",
    label_visibility="collapsed",
)
configured = configured_bundles()
if mode == "research":
    st.header(VIEWS[mode])
    tab = st.segmented_control(
        "Obszar badawczy",
        tuple(RESEARCH_TABS),
        format_func=RESEARCH_TABS.get,
        default="compare",
        required=True,
        key="research-tab",
        persist_state="session",
        label_visibility="collapsed",
        width="stretch",
        wrap=True,
    )
    if tab == "statistics":
        render_experiments(configured)
    else:
        if tab == "agents":
            st.caption("Eksperymentalna analiza specjalistów i weryfikatora Qwen.")
        render_analysis(f"research-{tab}", tab, configured, research=True)
else:
    st.header(VIEWS[mode])
    render_analysis("user", "layered", configured)
