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
    "unavailable": "Niedostępny silnik",
}
VERDICT_COLORS = {"safe": "green", "suspicious": "orange", "dangerous": "red"}
EXPLANATION_PREVIEW_CHARS = 320
RECOMMENDATION_PREVIEW_CHARS = 240
EVIDENCE_PREVIEW_CHARS = 160
EVIDENCE_PREVIEW_COUNT = 3


def preview_text(value, limit):
    text = " ".join(value.split())
    if len(text) <= limit:
        return text, False
    preview = shorten(text, width=limit, placeholder="…")
    return (preview if preview != "…" else text[: limit - 1] + "…"), True


def preview_evidence(values, mail):
    source = " ".join((mail or {}).get("text", "").split()).casefold()
    selected, seen, abridged = [], set(), False
    for value in values:
        normalized = " ".join(value.split()).casefold()
        if source and (
            normalized == source or (len(source) >= 40 and source in normalized)
        ):
            abridged = True
            continue
        if normalized in seen or len(selected) >= EVIDENCE_PREVIEW_COUNT:
            abridged = True
            continue
        seen.add(normalized)
        text, clipped = preview_text(value, EVIDENCE_PREVIEW_CHARS)
        selected.append(text)
        abridged |= clipped
    return selected, abridged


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
        return "Qwen zwrócił uzasadnienie lub zalecenie po angielsku mimo instrukcji językowej. Pokazano oryginalną odpowiedź."
    if "en" in estimate.get("detected", []) and estimate.get("code") == "mixed":
        return "Odpowiedź Qwen może zawierać angielskie fragmenty. Zachowano oryginał."
    return None


def render_completeness(status, missing=()):
    if status == "limited":
        stages = ", ".join(STAGE_LABELS.get(name, name) for name in missing)
        st.warning(
            "Analiza ograniczona"
            + (f" · brak pełnego wyniku: {stages}." if stages else ".")
        )
    elif status == "incomplete":
        st.error("Analiza nieukończona — brak pełnego wyniku.")
    else:
        st.caption("Analiza ukończona w dostępnym zakresie.")


def render_verdict(report, mail, *, title, engine=None, status="completed", missing=()):
    result = report["analysis"]
    with st.container(border=True):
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
        evidence, omitted = preview_evidence(result.get("evidence") or [], mail)
        recommendation, recommendation_clipped = preview_text(
            result["recommendation"], RECOMMENDATION_PREVIEW_CHARS
        )
        observations, action = st.columns([2, 1], gap="medium")
        with observations:
            st.text(explanation, width="stretch")
            if engine == "qwen" or report.get("engine") == "qwen":
                if notice := qwen_language_notice(result):
                    st.caption(notice)
            if report.get("score") is not None:
                st.caption(
                    f"Wynik klasyfikatora: {report['score']:.3f} (nie prawdopodobieństwo)"
                )
            categories = result.get("categories") or []
            if categories:
                st.caption(
                    "Kategorie: "
                    + ", ".join(CATEGORY_LABELS.get(name, name) for name in categories)
                )
            if evidence:
                st.markdown("**Najważniejsze obserwacje**")
                st.text("\n".join("• " + value for value in evidence), width="stretch")
        with action:
            st.markdown("**Zalecane działanie**")
            st.text(recommendation, width="stretch")
            render_completeness(status, missing)
            if result["verdict"] == "safe":
                st.caption(
                    "Brak wykrytych zagrożeń nie gwarantuje bezpieczeństwa wiadomości."
                )
        if clipped or omitted or recommendation_clipped:
            st.caption(
                "Skrócona prezentacja. Pełne uzasadnienie, obserwacje i zalecenie są w szczegółach wyniku."
            )


def render_card(name, item):
    with st.container(border=True):
        st.subheader(STAGE_LABELS.get(name, name))
        if item["status"] == "success":
            st.markdown(f"**{verdict_text(item['verdict'])}**")
            st.caption(f"Ryzyko: {LABELS[item['risk']]} · {item['seconds']:.3f} s")
            if item.get("score") is not None:
                st.caption(f"Wynik klasyfikatora: {item['score']:.3f}")
            if note := artifact_note(item.get("report") or {}):
                st.caption(note)
        else:
            color = "orange" if item["status"] == "unavailable" else "red"
            st.markdown(
                f":{color}[**{CASE_LABELS.get(item['status'], item['status'])}**]"
            )
            st.caption(f"Brak werdyktu · {item['seconds']:.3f} s")


def render_cards(results):
    if results:
        for column, (name, item) in zip(st.columns(len(results)), results.items()):
            with column:
                render_card(name, item)


def render_summary_details(results, final=None):
    with st.expander("Szczegółowe wyniki modeli"):
        if final is not None:
            render_item(final["role"], final)
        for name, item in results.items():
            render_item(name, item)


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


def render_qwen_diagnostics(diagnostics, label="Diagnostyka wydajności Qwen"):
    if diagnostics:
        with st.expander(label):
            st.caption(
                "Czasy serwera i tokeny pochodzą z metadanych Ollamy. Brak wartości oznacza brak pomiaru."
            )
            st.json(diagnostics, expanded=False)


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
        return
    with st.expander("Diagnostyka modelu Keras"):
        st.text("Model: " + report["model"])
        st.text(
            "Architektura: "
            + report.get("architecture", diagnostics.get("architecture", "niedostępna"))
        )
        st.caption("Wynik sieci nie jest skalibrowanym prawdopodobieństwem phishingu.")
        st.json(diagnostics, expanded=False)
        if diagnostics.get("tokens_omitted", 0):
            st.warning(
                "Model nie przetworzył całego tekstu: część tokenów została przycięta."
            )
        download = st.container()
    with st.expander("Analiza wpływu fragmentów"):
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
            st.write("Liczba zbadanych wariantów:", sensitivity["variants_evaluated"])
            st.write("Pominięte fragmenty:", sensitivity["fragments_skipped"])
        st.caption("Raport może zawierać fragmenty wiadomości; pobierz go świadomie.")
    with download:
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


def render_diagnostics(items, mail, key):
    grouped = {"qwen": {}, "xgboost": {}, "keras": {}}
    for name, item in items.items():
        report = item.get("report") or {}
        error = item.get("error") or {}
        diagnostics = report.get("diagnostics") or error.get("diagnostics")
        engine = item["engine"]
        if engine == "keras" and item["status"] == "success":
            render_keras_diagnostics(report, mail, key)
        elif diagnostics or item.get("truncation"):
            grouped[engine][STAGE_LABELS.get(name, name)] = {
                "diagnostics": diagnostics,
                "truncation": item.get("truncation"),
            }
    render_qwen_diagnostics(grouped["qwen"], "Diagnostyka Qwen")
    for engine in ("xgboost", "keras"):
        if grouped[engine]:
            with st.expander("Diagnostyka " + STAGE_LABELS[engine]):
                st.json(grouped[engine], expanded=False)


def render_error_diagnostics(engine, error):
    diagnostics = error.get("diagnostics")
    if engine == "qwen":
        render_qwen_diagnostics(diagnostics)
    elif diagnostics:
        with st.expander(f"Diagnostyka błędu {ENGINE_LABELS.get(engine, engine)}"):
            st.json(diagnostics)


def render_technical(report):
    technical = report.get("technical")
    language = report.get("language")
    if technical or language:
        with st.expander("Nagłówki i nadawca"):
            if language:
                st.caption(
                    f"Rozpoznany język: {language['code']} ({language['status']})."
                )
            if technical:
                st.json(technical["headers"], expanded=False)
            else:
                st.caption("Brak danych technicznych.")
    if technical:
        with st.expander("SPF, DKIM, DMARC"):
            st.caption("Deklarowane wyniki autentykacji, bez weryfikacji na żywo.")
            st.json(technical["authentication"], expanded=False)
        with st.expander("Linki i reputacja"):
            st.write("Struktura odnośników")
            st.json(technical["urls"], expanded=False)
            st.write("Reputacja domen")
            st.json(technical["reputation"], expanded=False)
            if technical["reputation"]["status"] != "disabled":
                st.caption(NOTICE)
        with st.expander("Załączniki"):
            st.json(technical["attachments"], expanded=False)
    if report.get("rule_signals"):
        with st.expander("Wskazania reguł"):
            render_rules(report["rule_signals"])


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


def render_raw(report, label="Surowy raport JSON"):
    with st.expander(label):
        st.json(report, expanded=False)


def detail_container(target):
    return target if target is not None else st.container()


def render_comparison(report, mail, key, details=None):
    st.subheader("Porównanie niezależnych modeli")
    render_cards(report["results"])
    agreement = report["agreement"]
    with st.container(border=True):
        left, right = st.columns(2)
        left.metric(
            "Zgodność werdyktów",
            "Nieustalona" if agreement is None else "Tak" if agreement else "Nie",
        )
        right.metric("Cały przebieg", f"{report['total_seconds']:.3f} s")
        st.caption(
            "Porównanie nie ma wspólnego werdyktu. Wyniki liczbowe nie są prawdopodobieństwami."
        )
        render_completeness(
            report_status(report),
            tuple(
                name
                for name, item in report["results"].items()
                if item["status"] != "success"
            ),
        )
    download = st.container()
    with detail_container(details):
        render_summary_details(report["results"])
        render_technical(report)
        render_diagnostics(report["results"], mail, key)
        render_limitations(report, report["results"].values(), comparison=True)
        render_raw(report)
    with download:
        download_json(
            "Pobierz porównanie JSON", report, "comparison.json", f"{key}-report"
        )


def render_decision(report, mail, key, details=None):
    final = report["final"]
    title = (
        "Decyzja końcowa Qwen"
        if final["role"] == "final"
        else "Decyzja weryfikatora Qwen"
    )
    if final["status"] == "success":
        render_verdict(
            final["report"],
            mail,
            title=title,
            engine="qwen",
            status=report["status"],
            missing=report.get("missing_stages", []),
        )
    else:
        with st.container(border=True):
            st.caption(title)
            st.header("Brak końcowego werdyktu")
            render_completeness("incomplete")
    render_cards(report["results"])
    st.caption(f"Cały przebieg: {report['total_seconds']:.3f} s")
    download = st.container()
    with detail_container(details):
        render_summary_details(report["results"], final)
        render_technical(report)
        items = {**report["results"], final["role"]: final}
        render_diagnostics(items, mail, key)
        render_limitations(report, items.values())
        render_raw(report)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_single(report, mail, key, engine, details=None):
    diagnostics = report.get("diagnostics") or {}
    render_verdict(report, mail, title=ENGINE_LABELS.get(engine, engine), engine=engine)
    download = st.container()
    with detail_container(details):
        with st.expander("Szczegółowe wyniki modeli"):
            render_identity(
                report,
                report.get(
                    "analysis_seconds",
                    diagnostics.get(
                        "elapsed_seconds", diagnostics.get("total_seconds")
                    ),
                ),
            )
            render_result(report)
        render_technical(report)
        render_diagnostics(
            {engine: {"engine": engine, "report": report, "status": "success"}},
            mail,
            key,
        )
        render_limitations(report)
        render_raw(report)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_report(report, mail, key, engine, *, research, details=None):
    if report.get("schema_version") == "batch-v1":
        render_batch(
            report, mail or {}, key, engine, research=research, details=details
        )
    elif engine == "compare":
        render_comparison(report, mail, key, details)
    elif engine in ("layered", "agents"):
        render_decision(report, mail, key, details)
    else:
        render_single(report, mail, key, engine, details)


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
    st.caption(f"Cały pakiet: {report['total_seconds']:.3f} s")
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
        )
    else:
        error = item["error"]
        st.error(f"{CASE_LABELS[item['status']]}: {error['message']} ({error['code']})")
        if research:
            render_error_diagnostics(engine, error)
    download_json(
        "Pobierz zbiorczy raport JSON", report, "batch-report.json", f"{key}-batch"
    )
    with detail_container(details):
        render_raw(report, "Surowy raport pakietu JSON")
