import argparse

from ai_email_security.experiment_charts import export_visualizations


def main():
    parser = argparse.ArgumentParser(
        description="Zapis lokalnych wykresów istniejącego eksperymentu, bez ponownej analizy."
    )
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    print(export_visualizations(args.report))


if __name__ == "__main__":
    main()
