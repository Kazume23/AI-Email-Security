from collections import Counter
from pathlib import Path

import altair as alt

from .artifacts import identifier, sha256_file, write_json
from .experiment_summary import continuous_scores
from .research_reports import (
    configuration_kind,
    load_experiment,
    metric_csv,
    scope_note,
)


CHART_TITLES = {
    "confusion": "Macierze pomyłek (udane analizy)",
    "effectiveness": "Porównanie skuteczności (udane analizy)",
    "false_positive_rate": "Odsetek fałszywych alarmów",
    "operational": "Pokrycie i skuteczność na wszystkich przypadkach",
    "scores": "Rozkłady wyników klasyfikatorów",
    "calibration": "Ocena kalibracji wyników liczbowych",
    "precision_recall": "Krzywe Precision–Recall",
    "roc": "Krzywe ROC",
    "language": "Porównanie języków PL i EN",
    "data_origin": "Wiadomości rzeczywiste i syntetyczne",
    "ai_generation": "Porównanie udokumentowanych metod AI",
    "categories": "Wyniki według kategorii wiadomości",
    "systems": "Niezależne modele i warianty systemowe",
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "fpr": "FPR",
    "coverage": "Pokrycie",
    "complete_execution_coverage": "Pełne wykonanie",
    "all_case_correct_rate": "Poprawne / wszystkie",
    "all_attack_detection_rate": "Wykryte / wszystkie ataki",
}
SCORE_BINS = 10
MAX_CURVE_POINTS = 1000
CLASS_NAMES = {0: "Legalna", 1: "Atak"}


def chart(data):
    return alt.Chart(alt.InlineData(values=data))


def title(name, subtitle=None):
    return alt.TitleParams(text=CHART_TITLES[name], subtitle=subtitle or [])


def metric_value(metrics, name):
    if name in metrics["operational"]:
        value = metrics["operational"][name]
        denominator = (
            metrics["classes"]["1"]
            if name == "all_attack_detection_rate"
            else metrics["count"]
        )
    else:
        value = metrics.get(name)
        denominator = metrics["denominators"].get(name, metrics["count"])
    return value, denominator


def metric_points(metrics, names, keys, **context):
    records = []
    for name in names:
        values = metrics[name]
        for key in keys:
            value, denominator = metric_value(values, key)
            if value is not None:
                records.append(
                    {
                        "configuration": name,
                        "metric": METRIC_LABELS[key],
                        "value": value,
                        "n": denominator,
                        **context,
                    }
                )
    return records


def rate_plot(
    records, names, keys, name, *, color="configuration", groups=False, subtitle=None
):
    if not records:
        return None
    axis = alt.Axis(format=".0%")
    base = chart(records)
    if groups:
        base = base.mark_point(filled=True, size=75)
    else:
        base = base.mark_bar()
    color_title = (
        "Grupa" if color == "group" else "Rodzaj" if color == "kind" else "Konfiguracja"
    )
    base = base.encode(
        x=alt.X("value:Q", title="Wartość", scale=alt.Scale(domain=[0, 1]), axis=axis),
        y=alt.Y(
            "configuration:N",
            title=None,
            sort=list(names),
            axis=alt.Axis(labelLimit=180),
        ),
        color=alt.Color(
            f"{color}:N",
            title=color_title,
            legend=None if color == "configuration" else alt.Legend(orient="bottom"),
        ),
        tooltip=[
            "configuration:N",
            "metric:N",
            alt.Tooltip("value:Q", format=".3f"),
            alt.Tooltip("n:Q", title="Mianownik"),
            *([f"{color}:N"] if color != "configuration" else []),
        ],
    ).properties(width=195 if len(keys) > 1 else 420, height=max(100, 25 * len(names)))
    if len(keys) > 1:
        base = base.facet(
            column=alt.Column(
                "metric:N", title=None, sort=[METRIC_LABELS[key] for key in keys]
            )
        )
    return base.properties(title=title(name, subtitle))


def metric_chart(report, keys, name):
    records = metric_points(report["summary"]["engines"], report["names"], keys)
    return rate_plot(records, report["names"], keys, name)


def confusion_chart(report):
    records = []
    missing = []
    for name, result in report["summary"]["engines"].items():
        if not result["success"]:
            missing.append(name)
            continue
        for label, warning, count in (
            (0, False, result["tn"]),
            (0, True, result["fp"]),
            (1, False, result["fn"]),
            (1, True, result["tp"]),
        ):
            records.append(
                {
                    "configuration": name,
                    "actual": CLASS_NAMES[label],
                    "prediction": "Ostrzeżenie" if warning else "Bez ostrzeżenia",
                    "count": count,
                    "successful": result["success"],
                    "total": result["count"],
                }
            )
    if not records:
        return None
    base = chart(records).encode(
        x=alt.X(
            "prediction:N",
            title="Predykcja",
            sort=["Bez ostrzeżenia", "Ostrzeżenie"],
            axis=alt.Axis(labelAngle=-25, labelLimit=140),
        ),
        y=alt.Y("actual:N", title="Etykieta", sort=["Legalna", "Atak"]),
        tooltip=[
            "configuration:N",
            "actual:N",
            "prediction:N",
            "count:Q",
            "successful:Q",
            "total:Q",
        ],
    )
    max_count = max(record["count"] for record in records)
    cells = base.mark_rect().encode(
        color=alt.Color("count:Q", title="Liczba", scale=alt.Scale(scheme="blues"))
    )
    text = base.mark_text(fontSize=13).encode(
        text="count:Q",
        color=alt.condition(
            alt.datum.count > max_count / 2, alt.value("white"), alt.value("#172533")
        ),
    )
    notes = ["Niewydane werdykty nie są włączone do macierzy."]
    if missing:
        notes.append("Brak udanych analiz: " + ", ".join(missing) + ".")
    return (
        (cells + text)
        .properties(width=145, height=100)
        .facet(
            facet=alt.Facet("configuration:N", title=None, sort=list(report["names"])),
            columns=3,
        )
        .properties(title=title("confusion", notes))
    )


def score_chart(report):
    records = []
    for name in report["names"]:
        pairs = continuous_scores(report["rows"], name)
        counts = Counter(
            (label, min(int(value * SCORE_BINS), SCORE_BINS - 1))
            for label, value in pairs
        )
        for label in sorted({label for label, _ in pairs}):
            for index in range(SCORE_BINS):
                records.append(
                    {
                        "configuration": name,
                        "class": CLASS_NAMES[label],
                        "start": index / SCORE_BINS,
                        "end": (index + 1) / SCORE_BINS,
                        "count": counts[label, index],
                    }
                )
    if not records:
        return None
    base = (
        chart(records)
        .mark_bar()
        .encode(
            x=alt.X(
                "start:Q",
                bin="binned",
                title="Wynik klasyfikatora",
                scale=alt.Scale(domain=[0, 1]),
            ),
            x2="end:Q",
            y=alt.Y("count:Q", title="Liczba wiadomości"),
            color=alt.Color("class:N", title="Etykieta"),
            tooltip=["configuration:N", "class:N", "start:Q", "end:Q", "count:Q"],
        )
        .properties(width=175, height=140)
    )
    return base.facet(
        facet=alt.Facet("configuration:N", title=None), columns=3
    ).properties(
        title=title(
            "scores", ["Wyniki liczbowe nie są kalibrowanymi prawdopodobieństwami."]
        )
    )


def calibration_chart(report):
    records = [
        {"configuration": name, **item}
        for name, calibration in report["summary"]["score_calibration"].items()
        if calibration["status"] == "computed"
        for item in calibration["bins"]
    ]
    if not records:
        return None
    x = alt.X("mean_score:Q", title="Średni wynik", scale=alt.Scale(domain=[0, 1]))
    y = alt.Y(
        "observed_positive_rate:Q",
        title="Obserwowany udział klasy 1",
        scale=alt.Scale(domain=[0, 1]),
    )
    reference = (
        chart(
            [
                {"mean_score": 0.0, "observed_positive_rate": 0.0},
                {"mean_score": 1.0, "observed_positive_rate": 1.0},
            ]
        )
        .mark_line(color="#888888", strokeDash=[5, 5])
        .encode(x=x, y=y)
    )
    points = (
        chart(records)
        .mark_point(filled=True, opacity=0.8)
        .encode(
            x=x,
            y=y,
            color=alt.Color("configuration:N", title="Konfiguracja"),
            size=alt.Size("count:Q", title="Liczba wiadomości"),
            tooltip=[
                "configuration:N",
                "lower:Q",
                "upper:Q",
                "count:Q",
                alt.Tooltip("mean_score:Q", format=".3f"),
                alt.Tooltip("observed_positive_rate:Q", format=".3f"),
            ],
        )
    )
    return (reference + points).properties(
        width=420,
        height=260,
        title=title(
            "calibration",
            [
                "Punkty: niepuste przedziały; linia: idealna zgodność w badanej próbie.",
                "Tylko udane analizy z wynikiem obu klas. Nie jest to gwarancja prawdopodobieństwa ataku.",
            ],
        ),
    )


def sampled_indices(count):
    if count <= MAX_CURVE_POINTS:
        return range(count)
    return [
        round(index * (count - 1) / (MAX_CURVE_POINTS - 1))
        for index in range(MAX_CURVE_POINTS)
    ]


def curve_chart(report, name):
    try:
        from sklearn.metrics import precision_recall_curve, roc_curve
    except ImportError:
        return None
    records, sampled = [], False
    for config in report["names"]:
        pairs = continuous_scores(report["rows"], config)
        labels = [label for label, _ in pairs]
        if set(labels) != {0, 1}:
            continue
        scores = [value for _, value in pairs]
        if name == "precision_recall":
            y, x, _ = precision_recall_curve(labels, scores)
        else:
            x, y, _ = roc_curve(labels, scores)
        sampled |= len(x) > MAX_CURVE_POINTS
        for index in sampled_indices(len(x)):
            records.append(
                {
                    "configuration": config,
                    "point": index,
                    "x": float(x[index]),
                    "y": float(y[index]),
                }
            )
    if not records:
        return None
    axes = ("Recall", "Precision") if name == "precision_recall" else ("FPR", "TPR")
    subtitles = ["Tylko udane analizy z ciągłym wynikiem obu klas."]
    if sampled:
        subtitles.append(
            f"Widok ograniczony do {MAX_CURVE_POINTS} punktów na konfigurację; AUC liczone na pełnych danych."
        )
    return (
        chart(records)
        .mark_line()
        .encode(
            x=alt.X("x:Q", title=axes[0], scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("y:Q", title=axes[1], scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("configuration:N", title="Konfiguracja"),
            order=alt.Order("point:Q"),
            tooltip=["configuration:N", "x:Q", "y:Q"],
        )
        .properties(width=420, height=260, title=title(name, subtitles))
    )


def group_chart(report, dimension, name, keys, selected=None):
    partitions = report["summary"]["groups"].get(dimension, {})
    groups = [
        group
        for group in partitions
        if group != "unknown" and (selected is None or group in selected)
    ]
    records = []
    for group in groups:
        records.extend(
            metric_points(
                partitions[group]["engines"], report["names"], keys, group=group
            )
        )
    absent = [group for group in selected or () if group not in groups]
    notes = [
        "Mianowniki zależą od udanych analiz w danej grupie; brakujące wartości nie są zerami."
    ]
    if absent:
        notes.append("Brak danych: " + ", ".join(absent) + ".")
    return rate_plot(
        records, report["names"], keys, name, color="group", groups=True, subtitle=notes
    )


def systems_chart(report):
    kinds = configuration_kind(report["run"])
    if not set(kinds.values()) & {"layered", "multiagent"}:
        return None
    keys = ("f1", "coverage", "all_case_correct_rate")
    records = metric_points(report["summary"]["engines"], report["names"], keys)
    for record in records:
        record["kind"] = kinds.get(record["configuration"], "standalone")
    return rate_plot(records, report["names"], keys, "systems", color="kind")


def build_charts(report):
    candidates = {
        "confusion": confusion_chart(report),
        "effectiveness": metric_chart(
            report, ("accuracy", "precision", "recall", "f1"), "effectiveness"
        ),
        "false_positive_rate": metric_chart(report, ("fpr",), "false_positive_rate"),
        "operational": metric_chart(
            report,
            (
                "coverage",
                "complete_execution_coverage",
                "all_case_correct_rate",
                "all_attack_detection_rate",
            ),
            "operational",
        ),
        "scores": score_chart(report),
        "calibration": calibration_chart(report),
        "precision_recall": curve_chart(report, "precision_recall"),
        "roc": curve_chart(report, "roc"),
        "language": group_chart(
            report, "language", "language", ("f1", "recall", "fpr"), ("pl", "en")
        ),
        "data_origin": group_chart(
            report,
            "data_origin",
            "data_origin",
            ("f1", "recall", "fpr"),
            ("real", "synthetic"),
        ),
        "ai_generation": group_chart(
            report,
            "ai_generation",
            "ai_generation",
            ("f1", "recall", "fpr"),
            ("ai_generated", "ai_modified", "non_ai_synthetic"),
        ),
        "categories": group_chart(report, "category", "categories", ("recall", "fpr")),
        "systems": systems_chart(report),
    }
    charts = {}
    for name, value in candidates.items():
        if value is None:
            continue
        existing = value.title.to_dict()
        notes = existing.get("subtitle", [])
        if isinstance(notes, str):
            notes = [notes]
        charts[name] = value.properties(title=title(name, [scope_note(report), *notes]))
    return charts, {
        name: "Brak odpowiednich danych lub mianowników"
        for name, value in candidates.items()
        if value is None
    }


def svg_bytes(value):
    import vl_convert

    return vl_convert.vegalite_to_svg(
        value.to_dict(), vl_version="6.4", allowed_base_urls=[]
    ).encode("utf-8")


def export_visualizations(folder):
    folder = Path(folder).resolve()
    report = load_experiment(folder)
    target = folder / "visualizations" / identifier()
    target.mkdir(parents=True, exist_ok=False)
    charts, unavailable = build_charts(report)
    exported = {}
    for name, value in charts.items():
        spec_path = target / f"{name}.json"
        write_json(spec_path, value.to_dict())
        entry = {
            "title": CHART_TITLES[name],
            "spec": spec_path.name,
            "spec_sha256": sha256_file(spec_path),
        }
        try:
            data = svg_bytes(value)
            svg_path = target / f"{name}.svg"
            with svg_path.open("xb") as stream:
                stream.write(data)
            entry.update(
                status="success", svg=svg_path.name, svg_sha256=sha256_file(svg_path)
            )
        except Exception as exc:
            entry.update(status="error", error_code=type(exc).__name__)
        exported[name] = entry
    for name, grouped in (("metrics.csv", False), ("group-metrics.csv", True)):
        with (target / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(metric_csv(report, grouped=grouped))
    write_json(
        target / "visualizations.json",
        {
            "run_id": report["run"]["run_id"],
            "dataset_kind": report["run"]["dataset_kind"],
            "integrity": report["integrity"],
            "charts": exported,
            "unavailable": unavailable,
        },
    )
    return target
