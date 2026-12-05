import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ai_email_security.config import SETTINGS, project_path
from ai_email_security.corpus_profiles import (
    PROFILE_SCHEMA,
    PROVENANCE_FIELDS,
    add_provenance,
    profile_policy,
    profile_source_reviewed,
)
from ai_email_security.text_features import PREPROCESSING_VERSION
from build_corpus import template_groups
from prepare_experiment import (
    FIELDS,
    SPLITS,
    assert_disjoint,
    candidate_specs,
    check_independence,
    describe,
    filter_groups,
    grouping_policy,
    historical_frames,
    load_candidates,
    partition_development,
    read_json,
    require_groups,
    require_mixed_source,
    sha256_file,
    verified_split,
    verify_file,
)

PROFILE_FIELDS = (*FIELDS, *PROVENANCE_FIELDS, "candidate")


def profile_grouping():
    return {**grouping_policy(), "version": "template-components-v3-unicode-family"}


def describe_profile(frame):
    result = describe(frame)
    result["by_language"] = {
        language: describe(part) for language, part in frame.groupby("language")
    }
    return result


def require_profile_groups(frame, policy, minimum, name):
    if (
        set(frame["language"]) != set(policy["languages"])
        or not frame["data_origin"].eq(policy["data_origin"]).all()
    ):
        raise ValueError(
            f"{name}: invalid language or data origin for selected profile"
        )
    for language in policy["languages"]:
        subset = frame[frame["language"] == language]
        require_groups(subset, minimum, f"{name}/{language}")
        require_mixed_source(subset, f"{name}/{language}", minimum)


def independence_frame(frame):
    result = frame[["source", "campaign"]].copy()
    result["campaign"] = result["campaign"].where(
        result["campaign"].ne(""), frame["template_id"]
    )
    return result


def assert_profile_disjoint(parts):
    assert_disjoint(parts)
    memberships = pd.concat(
        [
            frame[["campaign", "template_id"]].assign(split=name)
            for name, frame in parts.items()
        ]
    )
    for key in ("campaign", "template_id"):
        known = memberships[memberships[key].notna() & memberships[key].ne("")]
        if (known.groupby(key)["split"].nunique() > 1).any():
            raise ValueError(f"Leakage between profile splits: {key}")


def split_profile(development, independent, previous, policy):
    minimum_train = policy["min_train_groups_per_class_language"]
    minimum_eval = policy["min_evaluation_groups_per_class_language"]
    require_profile_groups(
        development, policy, minimum_train + 2 * minimum_eval, "development"
    )
    require_profile_groups(independent, policy, minimum_eval, "independent")
    check_independence(independence_frame(independent), independence_frame(previous))
    strata = development["language"] + ":" + development["label"].astype(str)
    parts = partition_development(development, independent, policy["seed"], strata)
    for name, frame in parts.items():
        require_profile_groups(
            frame, policy, minimum_train if name == "train" else minimum_eval, name
        )
    assert_profile_disjoint(parts)
    return parts


def approved_profile_manifest(folder, profile):
    manifest = read_json(folder / "manifest.json")
    policy = profile_policy(profile)
    sources = manifest.get("sources", [])
    if (
        manifest.get("schema_version") != PROFILE_SCHEMA
        or manifest.get("status") != "approved"
        or manifest.get("profile") != profile
        or manifest.get("policy") != policy
        or manifest.get("preprocessing") != PREPROCESSING_VERSION
        or manifest.get("grouping") != profile_grouping()
        or not sources
        or not all(profile_source_reviewed(spec, policy) for spec in sources)
        or len({spec["id"] for spec in sources}) != len(sources)
        or {spec["id"]: spec["sha256"] for spec in sources}
        != manifest.get("candidate_hashes")
        or set(manifest.get("splits", {})) != set(SPLITS)
    ):
        raise ValueError("Dataset is not approved under the selected research profile")
    verify_file(folder / "audit.json", manifest["audit_sha256"])
    audit = read_json(folder / "audit.json")
    if (
        audit.get("status") != "approved"
        or audit.get("candidate_errors")
        or any(
            audit.get(key) != manifest[key]
            for key in (
                "profile",
                "policy",
                "grouping",
                "historical_hashes",
                "candidate_hashes",
            )
        )
    ):
        raise ValueError("Profile audit does not match the approved dataset")
    for name in SPLITS:
        info = manifest["splits"][name]["by_language"]
        minimum = policy[
            "min_train_groups_per_class_language"
            if name == "train"
            else "min_evaluation_groups_per_class_language"
        ]
        if set(info) != set(policy["languages"]) or any(
            set(part["groups_per_class"]) != {"0", "1"}
            or min(part["groups_per_class"].values()) < minimum
            for part in info.values()
        ):
            raise ValueError(f"Insufficient recorded language groups: {name}")
    return manifest


def load_profile_split(folder, manifest, name):
    frame = verified_split(folder, manifest, name, PROFILE_FIELDS)
    policy = manifest["policy"]
    frame[["template_id", "generator", "generation_method"]] = frame[
        ["template_id", "generator", "generation_method"]
    ].fillna("")
    minimum = policy[
        "min_train_groups_per_class_language"
        if name == "train"
        else "min_evaluation_groups_per_class_language"
    ]
    require_profile_groups(frame, policy, minimum, name)
    sources = {spec["id"]: spec for spec in manifest["sources"]}
    if frame["candidate"].isna().any() or not set(frame["candidate"]) <= sources.keys():
        raise ValueError(f"Unknown source provenance: {name}")
    for candidate, subset in frame.groupby("candidate"):
        spec = sources[candidate]
        role = "independent" if name == "independent" else "development"
        if (
            not subset["source"].eq(spec["source"]).all()
            or spec["role"] != role
            or not subset["origin"].eq(role).all()
        ):
            raise ValueError(f"Inconsistent source role: {name}")
        expected = subset[list(PROVENANCE_FIELDS)].copy()
        add_provenance(expected, subset, spec)
        if not expected.equals(subset[list(PROVENANCE_FIELDS)]):
            raise ValueError(f"Inconsistent source provenance: {name}")
    if (
        describe_profile(frame)["by_language"]
        != manifest["splits"][name]["by_language"]
    ):
        raise ValueError(f"Recorded language distribution differs from split: {name}")
    return frame


def prepare_profile(profile, candidate_manifest, audit_only=True):
    policy = profile_policy(profile)
    candidate_manifest = Path(candidate_manifest).resolve()
    specs, base = candidate_specs(candidate_manifest)
    data = project_path("data")
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = data / "research" / profile / run
    output.mkdir(parents=True, exist_ok=False)
    audit = {
        "status": "audit_only",
        "profile": profile,
        "policy": policy,
        "grouping": profile_grouping(),
    }
    manifest = None
    try:
        historical, historical_hashes = historical_frames(data)
        frames, hashes, failures = load_candidates(
            specs, base, audit_only=audit_only, enrich=add_provenance
        )
        combined = pd.concat(historical + frames, ignore_index=True)
        for key in (*PROVENANCE_FIELDS, "candidate"):
            if key not in combined:
                combined[key] = ""
        combined["template_id"] = combined["template_id"].fillna("")
        combined["group"] = template_groups(
            combined["text"],
            combined["campaign"],
            families=combined["template_id"],
            unicode_text=True,
        )
        _, development, independent, checks = filter_groups(combined)
        audit.update(
            historical_hashes=historical_hashes,
            candidate_hashes=hashes,
            candidate_errors=failures,
            candidates={
                candidate: describe_profile(frame)
                for candidate, frame in combined[
                    combined["candidate"].notna() & combined["candidate"].ne("")
                ].groupby("candidate")
            },
            eligible_development=describe_profile(development),
            eligible_independent=describe_profile(independent),
            **checks,
        )
        if not audit_only:
            if failures or not all(
                profile_source_reviewed(spec, policy) for spec in specs
            ):
                raise ValueError(
                    "Every source must pass a profile-specific provenance review"
                )
            parts = split_profile(
                development,
                independent,
                combined[combined["origin"] != "independent"],
                policy,
            )
            manifest = {
                "schema_version": PROFILE_SCHEMA,
                "status": "approved",
                "profile": profile,
                "policy": policy,
                "grouping": profile_grouping(),
                "preprocessing": PREPROCESSING_VERSION,
                "historical_hashes": historical_hashes,
                "candidate_hashes": hashes,
                "source_sha256": sha256_file(candidate_manifest),
                "sources": [
                    {key: value for key, value in spec.items() if key != "path"}
                    for spec in specs
                ],
                "splits": {},
            }
            for name, frame in parts.items():
                path = output / f"{name}.jsonl"
                frame[list(PROFILE_FIELDS)].to_json(
                    path, orient="records", lines=True, force_ascii=False
                )
                manifest["splits"][name] = {
                    **describe_profile(frame),
                    "sha256": sha256_file(path),
                }
            audit["status"] = "approved"
    except (ValueError, OSError, KeyError) as exc:
        audit.update(status="rejected", reason=type(exc).__name__)
        raise
    finally:
        audit_path = output / "audit.json"
        audit_path.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("Audit:", audit_path)
    if manifest is not None:
        manifest["audit_sha256"] = sha256_file(audit_path)
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit separate research corpus profiles"
    )
    parser.add_argument(
        "--profile", choices=tuple(SETTINGS["corpus_profiles"]), required=True
    )
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    prepare_profile(args.profile, args.candidates, audit_only=not args.prepare)
