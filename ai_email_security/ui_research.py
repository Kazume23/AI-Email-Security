import json

import streamlit as st

from .artifacts import artifact_fingerprint, bundle_directory, read_json
from .config import project_path
from .experiment_charts import (
    CHART_TITLES,
    build_charts,
    export_visualizations,
    svg_bytes,
)
from .experiment_configs import valid_identifier
from .research_reports import (
    FILES,
    load_experiment,
    metric_csv,
    metric_records,
    scope_note,
)


DIMENSIONS = {
    "language": "Język",
    "data_origin": "Pochodzenie danych",
    "ai_generation": "Generatywna AI",
    "generation_method": "Metoda generowania",
    "category": "Kategoria",
    "source": "Źródło",
    "campaign": "Kampania",
}
CACHE_KEY = "research_view_cache"
REPORT_VIEWS = {
    "overview": "Przegląd",
    "groups": "Grupy badawcze",
    "cases": "Przypadki",
    "charts": "Wykresy",
}
SUMMARY_METRICS = {
    "configuration": "Konfiguracja",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "fpr": "FPR",
    "coverage": "Pokrycie",
    "fp": "FP",
    "fn": "FN",
    "mean_seconds": "Śr. czas (s)",
}
CASE_COLUMNS = {
    "id": "ID",
    "label": "Etykieta",
    "verdict": "Werdykt",
    "status": "Status",
    "correct": "Poprawna",
    "seconds": "Czas (s)",
}


def available_experiments(root):
    root = root.resolve()
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name, reverse=True)
    except OSError:
        return []
    runs = []
    for entry in entries:
        if not entry.is_dir() or not valid_identifier(entry.name):
            continue
        try:
            directory = bundle_directory(root, entry.name)
            artifact_fingerprint(directory, ("run.json", *FILES))
        except (OSError, ValueError):
            continue
        runs.append(entry.name)
    return runs


def cached_view(folder):
    fingerprint = (str(folder), artifact_fingerprint(folder, ("run.json", *FILES)))
    cached = st.session_state.get(CACHE_KEY)
    if cached is None or cached["fingerprint"] != fingerprint:
        report = load_experiment(folder)
        charts, unavailable = build_charts(report)
        cached = {
            "fingerprint": fingerprint,
            "report": report,
            "charts": charts,
            "unavailable": unavailable,
            "svgs": {},
        }
        st.session_state[CACHE_KEY] = cached
    return cached


def compact_table(records, columns):
    return [{label: row.get(key) for key, label in columns.items()} for row in records]


def render_metric_table(records):
    st.dataframe(
        compact_table(records, SUMMARY_METRICS),
        hide_index=True,
        column_config={
            label: st.column_config.NumberColumn(format="%.3f")
            for label in (
                "Precision",
                "Recall",
                "F1",
                "FPR",
                "Pokrycie",
                "Śr. czas (s)",
            )
        },
    )


def render_overview(report):
    summary, run = report["summary"], report["run"]
    if run.get("input_representation") == "normalized_corpus_text_no_original_headers":
        st.caption("Korpus tekstowy: bez oryginalnych nagłówków i załączników.")
    columns = st.columns(3)
    columns[0].metric("Wiadomości", summary["count"])
    columns[1].metric(
        "Legalne / ataki", f"{summary['classes']['0']} / {summary['classes']['1']}"
    )
    columns[2].metric("Wspólny podzbiór udanych", summary["shared_successful"]["count"])
    st.caption(
        f"Zgodność: {summary['agreement_count']} / {summary['agreement_denominator']} wspólnych udanych analiz."
    )
    scope = st.radio(
        "Zakres metryk",
        ("overall", "shared_successful"),
        horizontal=True,
        format_func=lambda value: {
            "overall": "Indywidualne metryki",
            "shared_successful": "Wspólny podzbiór",
        }[value],
        key="experiment-metric-scope",
        persist_state="session",
    )
    records = [row for row in metric_records(report) if row["dimension"] == scope]
    render_metric_table(records)
    st.caption(
        "Metryki klasyfikacji dotyczą udanych analiz; zgodność nie oznacza poprawności."
    )
    selected = summary if scope == "overall" else summary["shared_successful"]
    with st.expander("Pełne metryki i metodologia"):
        st.dataframe(records, hide_index=True)
        if run.get("independence", {}).get("qwen_pretraining_overlap") == "unknown":
            st.caption(
                "Nakładanie się danych z pretrainingiem Qwen pozostaje nieznane."
            )
        if (
            run.get("input_representation")
            == "normalized_corpus_text_no_original_headers"
        ):
            st.caption("Pełny profil oznacza pełną dostępną reprezentację.")
        st.caption(
            "Accuracy, Precision, Recall, F1, FPR i FNR dotyczą udanych analiz. Metryki all_case_correct_rate i all_attack_detection_rate uwzględniają wszystkie przypadki; braki werdyktu są liczone osobno."
        )
        st.caption(
            "Brier score i ECE opisują zgodność surowych wyników z etykietami (niższe wartości są lepsze). Są dostępne tylko przy wynikach liczbowych obu klas; nie kalibrują modelu ani nie zmieniają progów."
        )
        st.json(
            {
                name: {
                    "denominators": metrics["denominators"],
                    "operational": metrics["operational"],
                    "warning_quality": metrics["warning_quality"],
                    "score_calibration": selected["score_calibration"][name],
                }
                for name, metrics in selected["engines"].items()
            },
            expanded=False,
        )


def render_strata(report):
    st.subheader("Grupy badawcze")
    dimension = st.selectbox(
        "Podział danych",
        tuple(DIMENSIONS),
        format_func=DIMENSIONS.get,
        key="experiment-dimension",
        persist_state="session",
    )
    partitions = report["summary"]["groups"][dimension]
    if not partitions:
        st.info("Brak wyników w tym podziale.")
        return
    group = st.selectbox(
        "Grupa", tuple(sorted(partitions)), format_func=str, key="experiment-group"
    )
    records = [
        row
        for row in metric_records(report, grouped=True, dimension=dimension)
        if row["group"] == group
    ]
    render_metric_table(records)
    st.caption(
        f"Liczba przykładów w grupie: {partitions[group]['count']}. Brak mianownika oznacza brak metryki."
    )
    with st.expander("Pełne metryki grupy"):
        st.dataframe(records, hide_index=True)
        st.caption(
            "Język deklarowany i automatycznie rozpoznany są zapisane oddzielnie. Pochodzenie AI jest deklaracją udokumentowanej metody, nie oceną modelu."
        )


def render_cases(report):
    st.subheader("Wyniki poszczególnych przypadków")
    name = st.selectbox(
        "Konfiguracja wyników",
        report["names"],
        key="experiment-config",
        persist_state="session",
    )
    records = []
    for row in report["rows"]:
        item = row["results"][name]
        records.append(
            {
                **{
                    key: row.get(key)
                    for key in (
                        "id",
                        "label",
                        "source",
                        "category",
                        "language",
                        "data_origin",
                    )
                },
                **{
                    key: item.get(key)
                    for key in (
                        "model",
                        "status",
                        "execution_status",
                        "verdict",
                        "score",
                        "correct",
                        "seconds",
                        "component_seconds",
                        "error_code",
                    )
                },
            }
        )
    st.dataframe(compact_table(records, CASE_COLUMNS), hide_index=True, height=320)
    cases = {row["id"]: row for row in records}
    if cases:
        selected = st.selectbox(
            "Szczegóły przypadku",
            tuple(cases),
            key="experiment-case",
            persist_state="session",
        )
        with st.expander("Dane techniczne przypadku"):
            st.json(cases[selected], expanded=False)


def render_charts(folder, cached):
    charts, unavailable = cached["charts"], cached["unavailable"]
    st.subheader("Wykresy")
    if charts:
        name = st.selectbox(
            "Wykres",
            tuple(charts),
            format_func=CHART_TITLES.get,
            key="experiment-chart",
            persist_state="session",
        )
        value = charts[name]
        st.altair_chart(value, width="stretch")
    if unavailable:
        with st.expander("Niedostępne wykresy"):
            st.caption(
                "Brakuje danych dla: "
                + ", ".join(CHART_TITLES[name] for name in unavailable)
                + "."
            )
    with st.expander("Eksport wykresów"):
        if charts:
            render_chart_downloads(name, value, cached)
        if st.button("Zapisz wszystkie wykresy i tabele lokalnie"):
            save_visualizations(folder)


def render_chart_downloads(name, value, cached):
    st.download_button(
        "Pobierz specyfikację JSON",
        value.to_json(),
        file_name=f"{name}.json",
        mime="application/json",
        on_click="ignore",
    )
    if name not in cached["svgs"] and st.button(
        "Przygotuj wykres SVG", key=f"prepare-svg-{name}"
    ):
        try:
            with st.spinner("Przygotowywanie SVG…"):
                cached["svgs"][name] = svg_bytes(value)
        except Exception:
            st.warning(
                "Lokalny zapis SVG jest niedostępny; specyfikacja JSON pozostaje dostępna."
            )
    if name in cached["svgs"]:
        st.download_button(
            "Pobierz wykres SVG",
            cached["svgs"][name],
            file_name=f"{name}.svg",
            mime="image/svg+xml",
            on_click="ignore",
        )


def save_visualizations(folder):
    try:
        target = export_visualizations(folder)
        index = read_json(target / "visualizations.json")
        failed = sum(item["status"] != "success" for item in index["charts"].values())
        if failed:
            st.warning(
                f"Zapisano raport eksportu z {failed} nieukończonymi wykresami SVG."
            )
            st.text(str(target))
        else:
            st.success(f"Zapisano pliki: {target}")
    except (OSError, ValueError, RuntimeError):
        st.error(
            "Eksport nie został ukończony. Sprawdź integralność raportu i dostęp do katalogu."
        )


def render_exports(report):
    summary = {
        "run_id": report["run"]["run_id"],
        "dataset_kind": report["run"]["dataset_kind"],
        "run_status": report["run"]["status"],
        "integrity": report["integrity"],
        "scope": scope_note(report),
        "metric_source": "recorded_case_results",
        **report["summary"],
    }
    st.download_button(
        "Pobierz podsumowanie JSON",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        file_name="summary.json",
        mime="application/json",
        on_click="ignore",
    )
    st.download_button(
        "Pobierz metryki CSV",
        metric_csv(report),
        file_name="metrics.csv",
        mime="text/csv",
        on_click="ignore",
    )
    st.download_button(
        "Pobierz metryki grup CSV",
        metric_csv(report, grouped=True),
        file_name="group-metrics.csv",
        mime="text/csv",
        on_click="ignore",
    )


def render_research():
    st.subheader("Eksperymenty i wykresy")
    st.caption("Zapisane wyniki · bez uruchamiania modeli")
    root = (project_path("reports") / "experiments").resolve()
    runs = available_experiments(root)
    if not runs:
        st.session_state.pop(CACHE_KEY, None)
        st.info(
            "Brak zapisanych raportów. W PyCharm uruchom compare_models.py ze wskazanym manifestem, rodzajem zbioru i ograniczonym limitem."
        )
        return
    selected = st.selectbox(
        "Przebieg badawczy", runs, key="experiment-run", persist_state="session"
    )
    try:
        folder = bundle_directory(root, selected)
        cached = cached_view(folder)
    except Exception:
        st.session_state.pop(CACHE_KEY, None)
        st.error("Nie można odczytać raportu lub jego wyniki nie są spójne.")
        return
    report = cached["report"]
    st.warning(scope_note(report))
    view = st.segmented_control(
        "Sekcja raportu",
        tuple(REPORT_VIEWS),
        format_func=REPORT_VIEWS.get,
        default="overview",
        required=True,
        key="experiment-view",
        persist_state="session",
        width="stretch",
        wrap=True,
        label_visibility="collapsed",
    )
    if view == "overview":
        render_overview(report)
    elif view == "groups":
        render_strata(report)
    elif view == "cases":
        render_cases(report)
    else:
        render_charts(folder, cached)
    with st.expander("Eksport statystyk"):
        render_exports(report)
