import json
import re
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from ai_email_security.config import SETTINGS, project_path
from ai_email_security.text_features import prepare_text


def normalized_template(text, *, unicode_text=False):
    text = re.sub(r"https?://\S+|\S+@\S+", " entity ", text.casefold())
    if unicode_text:
        return re.sub(r"[\W\d_]+", " ", text)
    return re.sub(r"\d+|[^a-z\s]", " ", text)


def template_groups(
    texts, campaigns=None, *, families=None, unicode_text=False, include_heuristic=False
):
    settings = SETTINGS["training"]
    templates = (
        texts.map(lambda text: normalized_template(text, unicode_text=unicode_text))
        .str.split()
        .str.join(" ")
    )
    codes, unique = pd.factorize(templates, sort=False)
    if not len(unique):
        empty = np.array([], dtype=str)
        return (empty, empty) if include_heuristic else empty
    size = len(unique)
    graph = csr_matrix((size, size))
    if any(unique):
        vectors = TfidfVectorizer(
            max_features=settings["grouping_features"],
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
        ).fit_transform(unique)
        neighbors = NearestNeighbors(
            metric="cosine", radius=1 - settings["grouping_similarity"], n_jobs=2
        ).fit(vectors)
        batch = SETTINGS["experiment"]["grouping_batch_size"]
        graph = vstack(
            [
                neighbors.radius_neighbors_graph(
                    vectors[start : start + batch], mode="connectivity"
                )
                for start in range(0, size, batch)
            ],
            format="csr",
        )
    heuristic = (
        connected_components(graph, directed=False)[1][codes].astype(str)
        if include_heuristic
        else None
    )
    for memberships in (campaigns, families):
        if memberships is None:
            continue
        links = pd.DataFrame({"template": codes, "membership": memberships.to_numpy()})
        links = links[links["membership"].notna() & links["membership"].ne("")]
        first = links.groupby("membership")["template"].transform("first")
        graph = graph + csr_matrix(
            (np.ones(len(links)), (links["template"], first)), shape=(size, size)
        )
    _, groups = connected_components(graph, directed=False)
    consolidated = groups[codes].astype(str)
    return (heuristic, consolidated) if include_heuristic else consolidated


def build():
    folder = project_path("data")
    frames = []
    for name in SETTINGS["dataset"]["files"]:
        frame = pd.read_csv(folder / "raw" / name).fillna("")
        expected = 0 if name == "SpamAssasin.csv" else 1
        frame = frame[frame["label"] == expected][["subject", "body", "label"]].copy()
        frame["source"] = name
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["text"] = [
        prepare_text(s, b) for s, b in zip(combined["subject"], combined["body"])
    ]
    combined = combined[
        combined["text"].str.len().between(20, SETTINGS["limits"]["text_chars"])
    ]
    combined["normalized"] = (
        combined["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    )
    conflicts = combined.groupby("normalized")["label"].nunique()
    combined = combined[
        ~combined["normalized"].isin(conflicts[conflicts > 1].index)
    ].drop_duplicates("normalized")
    combined = combined.sample(frac=1, random_state=SETTINGS["training"]["seed"])
    combined = (
        combined.groupby("label")
        .head(SETTINGS["training"]["max_per_class"])
        .reset_index(drop=True)
    )
    groups = template_groups(combined["text"])
    combined["group"] = groups.astype(str)
    combined[["subject", "body", "label", "group", "source"]].to_csv(
        folder / "reviewed.csv", index=False
    )
    audit = {
        "counts": combined.groupby(["source", "label"]).size().to_dict(),
        "groups": int(len(set(groups))),
        "near_duplicate_cosine_threshold": SETTINGS["training"]["grouping_similarity"],
        "limitation": "Source labels retained. Near-duplicate grouping is heuristic; source and age confounding remain.",
    }
    audit["counts"] = {str(key): int(value) for key, value in audit["counts"].items()}
    (folder / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build()
