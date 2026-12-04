import argparse
import subprocess
import sys

from ai_email_security.experiments import run_experiment
from ai_email_security.comparison import INPUT_PROFILES
from ai_email_security.analyzer import ENGINES
from ai_email_security.experiment_configs import read_configurations


def main():
    parser = argparse.ArgumentParser(
        description="Porównanie modeli bez treningu i strojenia progów."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--dataset-kind",
        choices=["demonstration", "development", "independent"],
        required=True,
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--engines", nargs="+", choices=tuple(ENGINES))
    parser.add_argument(
        "--config", help="JSON with named, explicitly selected research configurations"
    )
    parser.add_argument("--input-profile", choices=INPUT_PROFILES)
    args = parser.parse_args()
    if args.config and (args.engines is not None or args.input_profile is not None):
        parser.error("--config cannot be combined with --engines or --input-profile")
    print(
        run_experiment(
            args.manifest,
            args.dataset_kind,
            args.limit,
            input_profile=args.input_profile or "existing_systems",
            engines=args.engines,
            configurations=read_configurations(args.config) if args.config else None,
        )
    )


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]])
        )
    main()
