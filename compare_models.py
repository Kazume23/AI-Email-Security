import argparse
import subprocess
import sys

from ai_email_security.experiments import run_experiment
from ai_email_security.comparison import INPUT_PROFILES
from ai_email_security.analyzer import ENGINES
from ai_email_security.config import SETTINGS
from ai_email_security.experiment_configs import read_configurations


def main():
    parser = argparse.ArgumentParser(
        description="Porównanie modeli bez treningu i strojenia progów."
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--manifest")
    sources.add_argument("--dataset", help="Approved prepared corpus directory")
    parser.add_argument(
        "--dataset-kind",
        choices=["demonstration", "development", "independent"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--engines", nargs="+", choices=tuple(ENGINES))
    parser.add_argument(
        "--config", help="JSON with named, explicitly selected research configurations"
    )
    parser.add_argument("--input-profile", choices=INPUT_PROFILES)
    parser.add_argument("--profile", choices=tuple(SETTINGS["corpus_profiles"]))
    parser.add_argument("--split", choices=("validation", "test", "independent"))
    parser.add_argument("--freeze-from", help="Complete validation run directory")
    parser.add_argument("--frozen", help="Original frozen.json for final evaluation")
    args = parser.parse_args()
    if args.config and (args.engines is not None or args.input_profile is not None):
        parser.error("--config cannot be combined with --engines or --input-profile")
    configurations = read_configurations(args.config) if args.config else None
    limit = 10 if args.limit is None else args.limit
    if args.dataset:
        from ai_email_security.research_protocol import (
            freeze_comparison,
            run_prepared_experiment,
        )

        if (
            configurations is None
            or args.dataset_kind
            or args.engines
            or args.input_profile
        ):
            parser.error(
                "--dataset requires named --config and a split or freeze operation"
            )
        if args.freeze_from:
            if args.split or args.frozen or args.limit is not None:
                parser.error(
                    "--freeze-from cannot be combined with a split, limit or frozen selection"
                )
            print(
                freeze_comparison(
                    args.freeze_from, args.dataset, configurations, args.profile
                )
            )
            return
        if not args.split or (args.split != "validation" and args.limit is None):
            parser.error(
                "Choose --split; final evaluation requires an explicit full --limit"
            )
        print(
            run_prepared_experiment(
                args.dataset,
                args.split,
                limit,
                configurations,
                profile=args.profile,
                frozen=args.frozen,
            )
        )
        return
    if (
        not args.dataset_kind
        or args.profile
        or args.split
        or args.freeze_from
        or args.frozen
    ):
        parser.error(
            "--manifest requires --dataset-kind and cannot be used with prepared-corpus operations"
        )
    print(
        run_experiment(
            args.manifest,
            args.dataset_kind,
            limit,
            input_profile=args.input_profile or "existing_systems",
            engines=args.engines,
            configurations=configurations,
        )
    )


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", __file__, *sys.argv[1:]])
        )
    main()
