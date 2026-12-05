import hashlib
import json
from textwrap import shorten

import streamlit as st

from .config import SETTINGS
from .language import detect_language
from .ollama_client import AnalysisError
from .reputation import NOTICE
from .reporting import report_status, report_verdict


LABELS = {
    "safe": "Nie wykryto zagrożeń",
    "suspicious": "Podejrzany",
    "dangerous": "Niebezpieczny",
    "low": "Niskie",
    "medium": "Średnie",
    "high": "Wysokie",
}
ENGINE_LABELS = {
    "qwen": "Qwen (Ollama)",
    "keras": "TensorFlow / Keras",
    "xgboost": "XGBoost",
    "compare": "Porównaj modele",
    "layered": "Pełna analiza warstwowa",
    "agents": "Analiza wieloagentowa (eksperymentalna)",
}
STAGE_LABELS = {
    "keras": "Keras",
    "xgboost": "XGBoost",
    "qwen": "Qwen",
    "social": "Agent socjotechniczny",
    "technical": "Agent techniczny",
    "verifier": "Weryfikator",
    "final": "Końcowa decyzja Qwen",
    "reputation": "Reputacja domen",
}
CATEGORY_LABELS = {
    "phishing": "Phishing",
    "spear_phishing": "Phishing ukierunkowany",
    "credential_theft": "Wyłudzenie danych logowania",
    "sensitive_information_theft": "Wyłudzenie poufnych informacji",
    "payment_fraud": "Oszustwo płatnicze",
    "impersonation": "Podszywanie się",
    "business_email_compromise": "Oszustwo BEC",
    "invoice_fraud": "Oszustwo fakturowe",
    "psychological_manipulation": "Manipulacja psychologiczna",
    "urgency_or_fear": "Presja czasu lub strach",
    "authority_pressure": "Nadużywanie autorytetu",
    "suspicious_link": "Podejrzany odnośnik",
    "attachment_lure": "Nakłanianie do otwarcia załącznika",
    "prompt_injection": "Próba manipulowania analizą",
}
CASE_LABELS = {
    "completed": "Zakończona",
    "limited": "Ograniczona",
    "incomplete": "Nieukończona",
    "rejected": "Odrzucona",
    "error": "Błąd",
    "unavailable": "Niedostępny",
}
VERDICT_COLORS = {"safe": "green", "suspicious": "orange", "dangerous": "red"}
EXPLANATION_PREVIEW_CHARS = 260
RECOMMENDATION_PREVIEW_CHARS = 200
RESULT_CARD_STYLE = """
<style>
.st-key-result-verdict, [class*="st-key-result-model-"] {
    background-color: #191919;
    border-radius: 0.6rem;
}
</style>
"""


def preview_text(value, limit):
    text = " ".join(value.split())
    if len(text) <= limit:
        return text, False
    preview = shorten(text, width=limit, placeholder="…")
    return (preview if preview != "…" else text[: limit - 1] + "…"), True


def artifact_note(report):
    profile = report.get("research_profile") or report.get("profile")
    if report.get("purpose") == "development_only" or (
        isinstance(profile, str) and profile.startswith("development_")
    ):
        return "Model rozwojowy (development_only)"
    if (
        profile == "historical"
        or report.get("model") == SETTINGS["experiment"]["baseline_id"]
    ):
        return "Model historyczny"
    if report.get("training_data_origin") == "synthetic":
        return "Trening na danych syntetycznych"
    return None


def verdict_text(verdict):
    return f":{VERDICT_COLORS[verdict]}[{LABELS[verdict]}]"


def qwen_language_notice(analysis):
    text = "\n".join(analysis.get(key, "") for key in ("explanation", "recommendation"))
    signature = hashlib.sha256(text.encode("utf-8")).hexdigest()
    checked = st.session_state.setdefault("qwen_language_checks", {})
    if signature not in checked:
        if len(checked) >= 16:
            checked.clear()
        checked[signature] = detect_language("", text)
    estimate = checked[signature]
    if estimate.get("code") == "en":
        return "Qwen: odpowiedź po angielsku (oryginał)."
    if "en" in estimate.get("detected", []) and estimate.get("code") == "mixed":
        return "Qwen: możliwy mieszany język odpowiedzi."
    return None


def render_completeness(status, missing=()):
    if status == "limited":
        stages = ", ".join(STAGE_LABELS.get(name, name) for name in missing)
        st.warning("Analiza ograniczona" + (f" · brak: {stages}." if stages else "."))
    elif status == "incomplete":
        st.error("Analiza nieukończona.")
    else:
        st.caption("Pełna w dostępnym zakresie.")


def render_verdict(report, *, title, engine=None, status="completed", missing=()):
    result = report["analysis"]
    with st.container(border=True, key="result-verdict", gap="xsmall"):
        st.caption(title)
        verdict, risk = st.columns([3, 1])
        with verdict:
            st.header(verdict_text(result["verdict"]))
            if note := artifact_note(report):
                st.caption(note)
        risk.metric("Ryzyko", LABELS[result["risk"]])
        explanation, clipped = preview_text(
            result["explanation"], EXPLANATION_PREVIEW_CHARS
        )
        recommendation, recommendation_clipped = preview_text(
            result["recommendation"], RECOMMENDATION_PREVIEW_CHARS
        )
        summary, action = st.columns([2, 1], gap="medium")
        with summary:
            st.text(explanation, width="stretch")
            if engine == "qwen" or report.get("engine") == "qwen":
                if notice := qwen_language_notice(result):
                    st.caption(notice)
            if report.get("score") is not None:
                st.caption(f"Wynik: {report['score']:.3f} (nie prawdopodobieństwo)")
        with action:
            st.markdown("**Zalecane działanie**")
            st.text(recommendation, width="stretch")
        render_completeness(status, missing)
        notes = []
        if result["verdict"] == "safe":
            notes.append("Brak wykrycia nie gwarantuje bezpieczeństwa.")
        if clipped or recommendation_clipped:
            notes.append("Pełny tekst w szczegółach.")
        if notes:
            st.caption(" ".join(notes))


def render_card(name, item):
    with st.container(border=True, key=f"result-model-{name}", gap="xsmall"):
        st.subheader(STAGE_LABELS.get(name, name))
        if item["status"] == "success":
            st.markdown(f"**{verdict_text(item['verdict'])}**")
            stats = f"Ryzyko: {LABELS[item['risk']]} · {item['seconds']:.2f} s"
            if item.get("score") is not None:
                stats += f" · Wynik: {item['score']:.3f}"
            st.caption(stats)
            if note := artifact_note(item.get("report") or {}):
                st.caption(note)
        else:
            color = "orange" if item["status"] == "unavailable" else "red"
            st.markdown(
                f":{color}[**{CASE_LABELS.get(item['status'], item['status'])}**]"
            )
            st.caption(f"Czas: {item['seconds']:.2f} s")


def render_cards(results):
    if results:
        for column, (name, item) in zip(st.columns(len(results)), results.items()):
            with column:
                render_card(name, item)


def render_summary_details(items, key):
    with st.expander("Szczegóły modeli"):
        names = tuple(items)
        if not names:
            st.caption("Brak wyników modeli.")
            return
        name = (
            st.selectbox(
                "Model / etap",
                names,
                format_func=lambda value: STAGE_LABELS.get(value, value),
                key=f"{key}-detail-model",
                persist_state="session",
            )
            if len(names) > 1
            else names[0]
        )
        render_item(name, items[name])


def render_identity(report, seconds=None):
    if report.get("model") or seconds is not None:
        identity = f"Model: {report.get('model') or 'niedostępny'}"
        if report.get("architecture"):
            identity += f" • architektura: {report['architecture']}"
        if seconds is not None:
            identity += f" • czas: {seconds:.3f} s"
        st.caption(identity)
    metadata = {
        key: report[key]
        for key in (
            "model_sha256",
            "vectorizer_sha256",
            "experiment_id",
            "dataset_id",
            "research_profile",
            "training_languages",
            "training_data_origin",
            "model_versions",
            "model_settings",
            "language_scope",
        )
        if report.get(key) is not None
    }
    if metadata:
        st.json(metadata, expanded=False)


def render_result(report):
    result = report["analysis"]
    st.write(LABELS[result["verdict"]])
    st.write("Ryzyko: " + LABELS[result["risk"]])
    if report.get("score") is not None and report.get("thresholds"):
        thresholds = report["thresholds"]
        st.caption(
            f"Wynik klasyfikatora {report['score']:.3f} • progi {thresholds['low']:.3f} / {thresholds['high']:.3f}"
        )
    if result.get("categories"):
        st.text(
            "Kategorie: "
            + ", ".join(
                CATEGORY_LABELS.get(name, name) for name in result["categories"]
            )
        )
    st.text(result["explanation"])
    for item in result["evidence"]:
        st.text("• " + item)
    st.write("Zalecenie")
    st.text(result["recommendation"])


def render_rules(signals):
    if signals:
        st.caption(
            "Wskazania reguł są obserwacjami, nie rozstrzygają o ataku i nie zmieniają wyniku klasyfikatora tekstu."
        )
        for signal in signals:
            st.text("• " + signal)


def download_json(label, report, filename, key):
    st.download_button(
        label,
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        file_name=filename,
        mime="application/json",
        key=key,
        on_click="ignore",
    )


def render_keras_diagnostics(report, mail, key):
    diagnostics = report.get("diagnostics")
    if not diagnostics:
        st.caption("Brak diagnostyki Keras w tym przebiegu.")
        return
    st.json(diagnostics, expanded=False)
    if diagnostics.get("tokens_omitted", 0):
        st.caption("Część tokenów została przycięta.")
    st.markdown("**Analiza wpływu fragmentów**")
    if st.button(
        "Zbadaj wpływ fragmentów",
        disabled=mail is None
        or report.get("score") is None
        or not SETTINGS.get("diagnostics", {}).get("text_influence_enabled", True),
        key=f"{key}-influence",
    ):
        from .keras_diagnostics import influence

        try:
            with st.spinner("Sprawdzanie wariantów wiadomości…"):
                report["text_influence"] = influence(
                    mail,
                    report["model"],
                    report["score"],
                    expected_hash=report.get("model_sha256"),
                )
        except (AnalysisError, ValueError, RuntimeError):
            st.error("Diagnostyka fragmentów nie została ukończona.")
    if "text_influence" in report:
        sensitivity = report["text_influence"]
        st.caption(sensitivity["limitations"])
        st.dataframe(sensitivity["fragments"], hide_index=True)
        st.caption(
            f"Warianty: {sensitivity['variants_evaluated']} · pominięte fragmenty: {sensitivity['fragments_skipped']}"
        )
    st.caption("Raport może zawierać fragmenty wiadomości.")
    download_json(
        "Pobierz diagnostykę JSON",
        {
            "diagnostics": diagnostics,
            "rule_signals": report["rule_signals"],
            "text_influence": report.get("text_influence"),
        },
        "keras-diagnostics.json",
        f"{key}-diagnostics",
    )


def render_item(name, item):
    st.subheader(STAGE_LABELS.get(name, name))
    if item["status"] != "success":
        render_identity({"model": item["model"]}, item["seconds"])
        st.error(f"{item['error']['message']} ({item['error']['code']})")
        return
    report = item["report"]
    render_identity(report, item["seconds"])
    render_result(report)
    if item["engine"] == "qwen" and (
        notice := qwen_language_notice(report["analysis"])
    ):
        st.caption(notice)
    limitations = [
        *limitations_for(report),
        *(report["analysis"].get("limitations") or []),
    ]
    if limitations:
        st.markdown("**Ograniczenia modelu**")
        for value in dict.fromkeys(limitations):
            st.text(value, width="stretch")


def render_diagnostics(items, mail, key):
    grouped = {}
    keras_report = None
    for name, item in items.items():
        report = item.get("report") or {}
        error = item.get("error") or {}
        diagnostics = report.get("diagnostics") or error.get("diagnostics")
        engine = item["engine"]
        sections = grouped.setdefault(engine, {})
        if engine == "keras" and item["status"] == "success":
            keras_report = report
        elif diagnostics or item.get("truncation"):
            sections[STAGE_LABELS.get(name, name)] = {
                "diagnostics": diagnostics,
                "truncation": item.get("truncation"),
            }
    with st.expander("Diagnostyka"):
        names = tuple(grouped)
        if not names:
            st.caption("Brak diagnostyki.")
            return
        selected = (
            st.selectbox(
                "Silnik",
                names,
                format_func=lambda value: STAGE_LABELS.get(value, value),
                index=names.index("keras") if "keras" in names else 0,
                key=f"{key}-detail-diagnostics",
                persist_state="session",
            )
            if len(names) > 1
            else names[0]
        )
        if selected == "keras" and keras_report is not None:
            render_keras_diagnostics(keras_report, mail, key)
        elif grouped[selected]:
            if selected == "qwen":
                st.caption("Czasy i tokeny: metadane Ollamy.")
            st.json(grouped[selected], expanded=False)
        else:
            st.caption("Brak dodatkowych danych.")


def render_error_diagnostics(engine, error):
    with st.expander("Diagnostyka"):
        st.caption(ENGINE_LABELS.get(engine, engine))
        st.text(f"{error['message']} ({error['code']})", width="stretch")
        if error.get("diagnostics"):
            st.json(error["diagnostics"], expanded=False)


TECHNICAL_VIEWS = {
    "headers": "Nagłówki",
    "authentication": "SPF / DKIM / DMARC",
    "urls": "Linki i reputacja",
    "attachments": "Załączniki",
    "rules": "Reguły",
}


def render_technical(report, key):
    technical = report.get("technical")
    language = report.get("language")
    with st.expander("Szczegóły analizy technicznej"):
        view = st.segmented_control(
            "Zakres",
            tuple(TECHNICAL_VIEWS),
            format_func=TECHNICAL_VIEWS.get,
            default="headers",
            required=True,
            key=f"{key}-detail-technical",
            persist_state="session",
            width="stretch",
            wrap=True,
            label_visibility="collapsed",
        )
        if view == "headers":
            if language:
                st.caption(f"Język: {language['code']} ({language['status']}).")
            if technical:
                st.json(technical["headers"], expanded=False)
            else:
                st.caption("Brak danych technicznych.")
        elif view == "rules":
            if report.get("rule_signals"):
                render_rules(report["rule_signals"])
            else:
                st.caption("Brak wskazań reguł.")
        elif not technical:
            st.caption("Brak danych technicznych w tym wariancie.")
        elif view == "authentication":
            st.caption("Deklarowane wyniki, bez weryfikacji na żywo.")
            st.json(technical["authentication"], expanded=False)
        elif view == "urls":
            st.caption("Odnośniki")
            st.json(technical["urls"], expanded=False)
            st.caption("Reputacja domen")
            st.json(technical["reputation"], expanded=False)
            if technical["reputation"]["status"] != "disabled":
                st.caption(NOTICE)
        elif view == "attachments":
            st.json(technical["attachments"], expanded=False)


def limitations_for(report):
    limitations = report.get("limitations") or []
    return [limitations] if isinstance(limitations, str) else list(limitations)


def render_limitations(report, items=(), *, comparison=False):
    values = []
    reports = [report, *(item.get("report") or {} for item in items)]
    for component in reports:
        values.extend(limitations_for(component))
        values.extend((component.get("analysis") or {}).get("limitations") or [])
    with st.expander("Ograniczenia analizy"):
        if comparison:
            st.caption(
                "Qwen otrzymuje treść i dostępne informacje techniczne; klasyfikatory tekstowe tylko temat i treść. Wynik liczbowy nie jest prawdopodobieństwem."
            )
        for value in dict.fromkeys(values):
            st.text(value, width="stretch")
        if not values and not comparison:
            st.caption("Brak dodatkowych ograniczeń w raporcie.")


def render_raw(report, key, aggregate=None):
    with st.expander("Surowy JSON"):
        value = report
        if aggregate is not None:
            scope = st.radio(
                "Raport",
                ("message", "batch"),
                horizontal=True,
                format_func=lambda item: "Wiadomość" if item == "message" else "Pakiet",
                key=f"{key}-detail-raw",
                persist_state="session",
            )
            value = aggregate if scope == "batch" else report
        st.json(value, expanded=False)


def detail_container(target):
    return target if target is not None else st.container()


def render_detail_sections(
    report, items, mail, key, details, aggregate=None, *, comparison=False
):
    with detail_container(details):
        render_summary_details(items, key)
        render_technical(report, key)
        render_diagnostics(items, mail, key)
        render_raw(report, key, aggregate)
        render_limitations(report, items.values(), comparison=comparison)


def render_comparison(report, mail, key, details=None, aggregate=None):
    st.subheader("Porównanie niezależnych modeli")
    render_cards(report["results"])
    agreement = report["agreement"]
    with st.container(border=True, key="result-verdict", gap="xsmall"):
        st.metric(
            "Zgodność werdyktów",
            "Nieustalona" if agreement is None else "Tak" if agreement else "Nie",
        )
        st.caption("Bez wspólnego werdyktu.")
        render_completeness(
            report_status(report),
            tuple(
                name
                for name, item in report["results"].items()
                if item["status"] != "success"
            ),
        )
    download = st.container()
    render_detail_sections(
        report, report["results"], mail, key, details, aggregate, comparison=True
    )
    with download:
        download_json(
            "Pobierz porównanie JSON", report, "comparison.json", f"{key}-report"
        )


def render_decision(report, mail, key, details=None, aggregate=None):
    final = report["final"]
    title = (
        "Decyzja końcowa Qwen"
        if final["role"] == "final"
        else "Decyzja weryfikatora Qwen"
    )
    if final["status"] == "success":
        render_verdict(
            final["report"],
            title=title,
            engine="qwen",
            status=report["status"],
            missing=report.get("missing_stages", []),
        )
    else:
        with st.container(border=True, key="result-verdict", gap="xsmall"):
            st.caption(title)
            st.header("Brak końcowego werdyktu")
            render_completeness("incomplete")
    render_cards(report["results"])
    download = st.container()
    items = {final["role"]: final, **report["results"]}
    render_detail_sections(report, items, mail, key, details, aggregate)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_single(report, mail, key, engine, details=None, aggregate=None):
    diagnostics = report.get("diagnostics") or {}
    render_verdict(report, title=ENGINE_LABELS.get(engine, engine), engine=engine)
    download = st.container()
    item = {
        "engine": engine,
        "report": report,
        "status": "success",
        "seconds": report.get(
            "analysis_seconds",
            diagnostics.get("elapsed_seconds", diagnostics.get("total_seconds")),
        ),
    }
    render_detail_sections(report, {engine: item}, mail, key, details, aggregate)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_report(report, mail, key, engine, *, research, details=None, aggregate=None):
    if report.get("schema_version") == "batch-v1":
        render_batch(
            report, mail or {}, key, engine, research=research, details=details
        )
    elif engine == "compare":
        render_comparison(report, mail, key, details, aggregate)
    elif engine in ("layered", "agents"):
        render_decision(report, mail, key, details, aggregate)
    else:
        render_single(report, mail, key, engine, details, aggregate)


def render_batch(report, prepared, key, engine, *, research, details=None):
    st.subheader("Wyniki pakietu wiadomości")
    statuses = report["statuses"]
    totals = st.columns(4)
    totals[0].metric("Wiadomości", report["count"])
    totals[1].metric("Ukończone", statuses.get("completed", 0))
    totals[2].metric("Ograniczone", statuses.get("limited", 0))
    totals[3].metric(
        "Pozostałe",
        report["count"] - statuses.get("completed", 0) - statuses.get("limited", 0),
    )
    items = report["results"]
    st.dataframe(
        [
            {
                "Wiadomość": item["index"] + 1,
                "Status": CASE_LABELS[item["status"]],
                "Werdykt": LABELS.get(report_verdict(item["report"]), "—"),
                "Czas (s)": round(item["seconds"], 3),
            }
            for item in items
        ],
        hide_index=True,
    )
    st.caption(
        "W porównaniu niezależnych modeli nie ma wspólnego werdyktu. Nieukończone analizy także nie otrzymują zastępczej klasy."
    )
    index = st.selectbox(
        "Szczegóły wiadomości",
        tuple(item["index"] for item in items),
        format_func=lambda i: f"Wiadomość {i + 1}",
        key=f"{key}-case",
        persist_state="session",
    )
    item = next(item for item in items if item["index"] == index)
    if item["report"]:
        render_report(
            item["report"],
            prepared.get(index),
            f"{key}-case-{index}",
            engine,
            research=research,
            details=details,
            aggregate=report,
        )
    else:
        error = item["error"]
        st.error(
            error["message"]
            if error.get("code") == "input_error"
            else "Analiza nieukończona. Szczegóły w diagnostyce."
        )
        with detail_container(details):
            render_error_diagnostics(engine, error)
            render_raw(report, key)
    download_json(
        "Pobierz zbiorczy raport JSON", report, "batch-report.json", f"{key}-batch"
    )
