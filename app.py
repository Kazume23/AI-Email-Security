import hashlib
import json

import streamlit as st

from ai_email_security.analyzer import ENGINES
from ai_email_security.config import SETTINGS
from ai_email_security.eml_reader import InputError
from ai_email_security.ollama_client import error_details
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
    requested_bundle,
    run_batch,
    run_one,
)


def choose_models(engine, research, compared):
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
        configured = requested_bundle(model)
        if research:
            artifacts = available_bundles(model)
            choice = st.selectbox(
                f"Artefakt {ENGINE_LABELS[model]}",
                [CONFIGURED, *artifacts],
                format_func=lambda value, current=configured: (
                    f"Z konfiguracji: {current or 'brak'}"
                    if value == CONFIGURED
                    else value
                ),
                key=f"bundle-{model}",
            )
            if choice != CONFIGURED:
                bundles[model] = choice
        identities[model] = bundles.get(model, configured)
        st.caption(
            f"Wybrany artefakt {ENGINE_LABELS[model]}: {identities[model] or 'brak dostępnego wskazania'}."
        )
    if "keras" in used:
        st.info(
            "Historyczny model Keras wykazywał nadmierną liczbę alarmów. Jakość nowych wersji wymaga niezależnej ewaluacji."
        )
    if "xgboost" in used and not identities.get("xgboost"):
        st.caption(
            "XGBoost wymaga wytrenowanego, zgodnego artefaktu. Brak modelu nie blokuje pozostałych etapów."
        )
    return bundles, identities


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
    )
    if kind == "eml":
        uploaded = st.file_uploader("Wiadomość e-mail (maks. 5 MB)", type=["eml"])
        content = uploaded.getvalue() if uploaded else None
        fingerprint = hashlib.sha256(content).hexdigest() if content else None
        ready = bool(content)
    elif kind == "batch":
        limits = SETTINGS["limits"]
        st.caption(
            f"Maksymalnie {limits['batch_files']} EML, po 5 MB i łącznie {limits['batch_bytes'] // (1024 * 1024)} MB. Wiadomości analizowane są kolejno."
        )
        files = st.file_uploader(
            "Wiadomości e-mail", type=["eml"], accept_multiple_files=True
        )
        content = tuple(uploaded.getvalue() for uploaded in files)
        fingerprint = tuple(hashlib.sha256(raw).hexdigest() for raw in content)
        ready = bool(content)
    else:
        subject = st.text_input("Temat")
        body = st.text_area("Treść wiadomości", height=220)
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
    ):
        st.session_state.pop(key, None)


st.set_page_config(page_title="AI Email Security", page_icon="✉️")
st.title("AI Email Security")
st.caption("Angielskie i polskie wiadomości • lokalna analiza Qwen / Keras / XGBoost")
mode = st.radio(
    "Tryb pracy",
    ("user", "research"),
    horizontal=True,
    format_func=lambda value: {"user": "Użytkownik", "research": "Badawczy"}[value],
)
research = mode == "research"
if research:
    section = st.radio(
        "Obszar badawczy",
        ("analysis", "statistics"),
        horizontal=True,
        format_func=lambda value: {
            "analysis": "Analiza wiadomości",
            "statistics": "Wyniki eksperymentów",
        }[value],
    )
    if section == "statistics":
        from ai_email_security.ui_research import render_research

        clear_results()
        st.session_state.pop("request_key", None)
        render_research()
        st.stop()
st.session_state.pop("research_view_cache", None)
compared = tuple(ENGINES)
if research:
    engine = st.selectbox(
        "Silnik analizy", tuple(ENGINE_LABELS), format_func=ENGINE_LABELS.get
    )
    if engine == "compare":
        compared = tuple(
            st.multiselect(
                "Porównywane silniki",
                tuple(ENGINES),
                default=list(ENGINES),
                format_func=ENGINE_LABELS.get,
            )
        )
else:
    engine = "layered"
    st.write(
        "Pełna analiza: informacje techniczne, dostępne klasyfikatory, niezależny Qwen i końcowa decyzja Qwen."
    )
bundles, identities = choose_models(engine, research, compared)
kind, content, fingerprint, ready = read_input()
st.caption(NOTICE)
reputation = st.checkbox("Sprawdź reputację domen (Google Safe Browsing)", value=False)

request_key = (
    mode,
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

submitted = st.button(
    "Analizuj",
    disabled=not ready or (engine == "compare" and not compared),
    type="primary",
)
if submitted:
    clear_results()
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
        progress.finish(status)
elif st.session_state.get("progress_events"):
    render_saved_progress(
        st.session_state["progress_events"], st.session_state["progress_status"]
    )

error = st.session_state.get("analysis_error")
if error:
    st.error(f"Analiza nie została ukończona. {error['message']} ({error['code']})")
    if research:
        render_error_diagnostics(engine, error)

report = st.session_state.get("report")
if report:
    render_report(
        report, st.session_state.get("prepared_mail"), "main", engine, research=research
    )

st.caption(
    "Analiza lokalna, z opcjonalnym sprawdzaniem reputacji domen po zaznaczeniu zgody. "
    "Załączników nie uruchamiamy ani nie skanujemy pod kątem malware, a linków nie odwiedzamy. "
    "Odporność na manipulowanie instrukcjami modelu nie jest gwarantowana."
)
if SETTINGS.get("diagnostics", {}).get("save_logs") is True:
    st.caption(
        "Włączono lokalny zapis technicznej diagnostyki Keras, bez treści wiadomości."
    )
else:
    st.caption(
        "Brak historii analiz na dysku. Raport pozostaje w bieżącej sesji, a zapis pliku wymaga świadomego pobrania."
    )
