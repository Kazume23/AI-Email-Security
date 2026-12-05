import json

import streamlit as st

from .config import SETTINGS
from .ollama_client import AnalysisError
from .reputation import NOTICE
from .reporting import report_verdict


LABELS = {
    "safe": "Bezpieczny",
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
    st.info(
        "Qwen otrzymuje treść i dostępne informacje techniczne, klasyfikatory tekstowe tylko temat i treść. Wyniki nie są skalibrowanymi prawdopodobieństwami."
    )
    for column, (name, item) in zip(
        st.columns(len(report["results"])), report["results"].items()
    ):
        with column:
            render_item(name, item, details=True)
    agreement = report["agreement"]
    st.write(
        "Zgodność werdyktów:",
        "nie można ustalić" if agreement is None else "tak" if agreement else "nie",
    )
    st.caption(
        f"Przygotowanie: {report['parsing_seconds']:.3f} s • cały przebieg: {report['total_seconds']:.3f} s"
    )
    render_rules(report["rule_signals"])
    render_technical(report)
    keras_report = report["results"].get("keras", {}).get("report")
    if keras_report:
        render_keras_diagnostics(keras_report, mail, key)
    download_json("Pobierz porównanie JSON", report, "comparison.json", f"{key}-report")


def render_decision(report, mail, key, *, research):
    final = report["final"]
    st.caption(
        "Decyzja końcowa Qwen"
        if final["role"] == "final"
        else "Decyzja weryfikatora Qwen"
    )
    if final["status"] == "success":
        render_identity(final["report"], final["seconds"])
        render_result(final["report"], rules=False)
        st.info(final["report"]["limitations"])
    else:
        st.error("Końcowa analiza nie została ukończona.")
        render_item(final["role"], final, details=research, heading=False)
    for limitation in report["limitations"]:
        st.warning(limitation)
    render_rules(report["rule_signals"])
    with st.expander(
        "Wyniki poszczególnych etapów", expanded=report["status"] != "completed"
    ):
        for name, item in report["results"].items():
            render_item(name, item)
    if research and final["status"] == "success":
        render_qwen_diagnostics(final["report"].get("diagnostics"))
    if research:
        for name, item in report["results"].items():
            render_item_diagnostics(name, item)
        keras_report = report["results"].get("keras", {}).get("report")
        if keras_report:
            render_keras_diagnostics(keras_report, mail, key)
    st.caption(f"Cały przebieg: {report['total_seconds']:.3f} s")
    render_technical(report)
    download_json("Pobierz raport JSON", report, "email-report.json", f"{key}-report")


def render_single(report, mail, key, engine):
    diagnostics = report.get("diagnostics") or {}
    render_identity(
        report,
        report.get(
            "analysis_seconds",
            diagnostics.get("elapsed_seconds", diagnostics.get("total_seconds")),
        ),
    )
    render_result(report)
    st.info(report["limitations"])
    render_technical(report)
    if engine == "keras":
        render_keras_diagnostics(report, mail, key)
    elif engine == "qwen":
        render_qwen_diagnostics(diagnostics)
    elif diagnostics:
        with st.expander("Diagnostyka XGBoost"):
            st.json(diagnostics)
    download_json("Pobierz raport JSON", report, "email-report.json", f"{key}-report")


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
