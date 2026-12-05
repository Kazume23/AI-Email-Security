import json
from textwrap import shorten

import streamlit as st

from .config import SETTINGS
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


def render_verdict(report, mail, *, title, status="completed", missing=()):
    result = report["analysis"]
    with st.container(border=True):
        st.caption(title)
        verdict, risk = st.columns([3, 1])
        with verdict:
            st.subheader(verdict_text(result["verdict"]))
            if note := artifact_note(report):
                st.caption(note)
        risk.metric("Ryzyko", LABELS[result["risk"]])
        explanation, clipped = preview_text(
            result["explanation"], EXPLANATION_PREVIEW_CHARS
        )
        st.text(explanation, width="stretch")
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
        evidence, omitted = preview_evidence(result.get("evidence") or [], mail)
        if evidence:
            st.markdown("**Najważniejsze obserwacje**")
            st.text("\n".join("• " + value for value in evidence), width="stretch")
        recommendation, recommendation_clipped = preview_text(
            result["recommendation"], RECOMMENDATION_PREVIEW_CHARS
        )
        st.markdown("**Zalecane działanie**")
        st.text(recommendation, width="stretch")
        if clipped or omitted or recommendation_clipped:
            st.caption(
                "Skrócona prezentacja. Pełne uzasadnienie, obserwacje i zalecenie są w szczegółach wyniku."
            )
        render_completeness(status, missing)
        if result["verdict"] == "safe":
            st.caption(
                "Brak wykrytych zagrożeń nie gwarantuje bezpieczeństwa wiadomości."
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


def render_result(report, *, heading=True, rules=True):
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
    if rules:
        render_rules(report["rule_signals"])
    st.write("Zalecenie")
    st.text(result["recommendation"])
    for limitation in result.get("limitations", []):
        st.text("Ograniczenie: " + limitation)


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
            st.json(diagnostics)


def download_json(label, report, filename, key):
    st.download_button(
        label,
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        file_name=filename,
        mime="application/json",
        key=key,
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
        st.json(diagnostics)
        render_rules(report["rule_signals"])
        if diagnostics.get("tokens_omitted", 0):
            st.warning(
                "Model nie przetworzył całego tekstu: część tokenów została przycięta."
            )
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


def render_item(name, item, *, details=False, heading=True):
    if heading:
        st.subheader(STAGE_LABELS.get(name, name))
    if item["status"] != "success":
        render_identity({"model": item["model"]}, item["seconds"])
        st.error(f"{item['error']['message']} ({item['error']['code']})")
        if details:
            render_item_diagnostics(name, item)
        return
    report = item["report"]
    render_identity(report, item["seconds"])
    render_result(report, heading=False, rules=False)
    if item.get("limitations"):
        st.caption(item["limitations"])
    if details:
        render_item_diagnostics(name, item)


def render_item_diagnostics(name, item):
    report = item.get("report") or {}
    error = item.get("error") or {}
    diagnostics = report.get("diagnostics") or error.get("diagnostics")
    if item.get("truncation"):
        st.json(item["truncation"])
    if item["engine"] == "qwen":
        render_qwen_diagnostics(
            diagnostics, "Diagnostyka: " + STAGE_LABELS.get(name, name)
        )
    elif item["engine"] == "xgboost" and diagnostics:
        with st.expander("Diagnostyka XGBoost"):
            st.json(diagnostics)
    elif item["engine"] == "keras" and item["status"] != "success" and diagnostics:
        with st.expander("Diagnostyka błędu Keras"):
            st.json(diagnostics)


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
    if language:
        st.caption(f"Rozpoznany język: {language['code']} ({language['status']}).")
    if not technical:
        return
    with st.expander("Szczegóły analizy technicznej"):
        for name, label in (
            ("headers", "Nagłówki"),
            ("authentication", "Deklarowana autentykacja"),
            ("urls", "Struktura odnośników"),
            ("attachments", "Załączniki"),
            ("reputation", "Reputacja domen"),
        ):
            st.write(label)
            st.json(technical[name])
            if name == "reputation" and technical[name]["status"] != "disabled":
                st.caption(NOTICE)


def render_comparison(report, mail, key):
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
    render_summary_details(report["results"])
    for name, item in report["results"].items():
        render_item_diagnostics(name, item)
    with st.expander("Ograniczenia analizy"):
        st.caption(
            "Qwen otrzymuje treść i dostępne informacje techniczne; klasyfikatory tekstowe tylko temat i treść."
        )
        render_rules(report["rule_signals"])
    render_technical(report)
    keras_report = report["results"].get("keras", {}).get("report")
    if keras_report:
        render_keras_diagnostics(keras_report, mail, key)
    with download:
        download_json(
            "Pobierz porównanie JSON", report, "comparison.json", f"{key}-report"
        )


def render_decision(report, mail, key, *, research):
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
            status=report["status"],
            missing=report.get("missing_stages", []),
        )
    else:
        with st.container(border=True):
            st.caption(title)
            st.subheader("Brak końcowego werdyktu")
            render_completeness("incomplete")
    render_cards(report["results"])
    st.caption(f"Cały przebieg: {report['total_seconds']:.3f} s")
    download = st.container()
    render_summary_details(report["results"], final)
    with st.expander("Ograniczenia analizy"):
        for limitation in report["limitations"]:
            st.text(limitation)
        if final.get("report"):
            st.text(final["report"]["limitations"])
        render_rules(report["rule_signals"])
    render_technical(report)
    if final.get("report"):
        render_qwen_diagnostics(
            final["report"].get("diagnostics"), "Diagnostyka decyzji Qwen"
        )
    else:
        render_item_diagnostics(final["role"], final)
    for name, item in report["results"].items():
        render_item_diagnostics(name, item)
    keras_report = report["results"].get("keras", {}).get("report")
    if keras_report:
        render_keras_diagnostics(keras_report, mail, key)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_single(report, mail, key, engine):
    diagnostics = report.get("diagnostics") or {}
    render_verdict(report, mail, title=ENGINE_LABELS.get(engine, engine))
    download = st.container()
    with st.expander("Szczegółowe wyniki modeli"):
        render_identity(
            report,
            report.get(
                "analysis_seconds",
                diagnostics.get("elapsed_seconds", diagnostics.get("total_seconds")),
            ),
        )
        render_result(report, heading=False, rules=False)
    with st.expander("Ograniczenia analizy"):
        st.text(report["limitations"])
        render_rules(report["rule_signals"])
    render_technical(report)
    if engine == "keras":
        render_keras_diagnostics(report, mail, key)
    elif engine == "qwen":
        render_qwen_diagnostics(diagnostics)
    elif diagnostics:
        with st.expander("Diagnostyka XGBoost"):
            st.json(diagnostics)
    with download:
        download_json(
            "Pobierz raport JSON", report, "email-report.json", f"{key}-report"
        )


def render_report(report, mail, key, engine, *, research):
    if report.get("schema_version") == "batch-v1":
        render_batch(report, mail or {}, key, engine, research=research)
    elif engine == "compare":
        render_comparison(report, mail, key)
    elif engine in ("layered", "agents"):
        render_decision(report, mail, key, research=research)
    else:
        render_single(report, mail, key, engine)


def render_batch(report, prepared, key, engine, *, research):
    st.subheader("Wyniki pakietu wiadomości")
    st.caption(
        f"Liczba wiadomości: {report['count']} • czas całego pakietu: {report['total_seconds']:.3f} s"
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
    )
    item = items[index]
    if item["report"]:
        render_report(
            item["report"],
            prepared.get(index),
            f"{key}-case-{index}",
            engine,
            research=research,
        )
    else:
        error = item["error"]
        st.error(f"{CASE_LABELS[item['status']]}: {error['message']} ({error['code']})")
        if research:
            render_error_diagnostics(engine, error)
    download_json(
        "Pobierz zbiorczy raport JSON", report, "batch-report.json", f"{key}-batch"
    )
