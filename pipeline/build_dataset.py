"""Merge editions, embed the abstracts and compute everything the site needs.

    python pipeline/build_dataset.py --seed <existing all_papers.csv> 2025 2026

Reads data/ismir/ismir_<year>.csv for the years given, replaces those years in
the seed table, and writes the merged table back to --out. Projections use a
fixed seed, so the same input gives the same map.
"""
import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SEED = 1987
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def project(job):
    name, X, method, dim = job
    from sklearn.decomposition import PCA
    if method == "tsne":
        from sklearn.manifold import TSNE
        Y = TSNE(n_components=dim, random_state=SEED, n_jobs=2).fit_transform(PCA(0.95, random_state=SEED).fit_transform(X))
    else:
        import umap
        kw = dict(metric="cosine", n_neighbors=20, min_dist=0.18) if method == "atlas" else {}
        if method == "space":
            kw = dict(metric="cosine", n_neighbors=20, min_dist=0.0)
        Y = umap.UMAP(n_components=dim, random_state=SEED, n_jobs=1, **kw).fit_transform(X)
    return name, Y


def clean_affiliations(s):
    s = str(s).replace('"', "").replace(">TWN | facility", ">TWN>facility")
    # two authors run together without a separator
    return re.sub(r">(education|company|facility|Unknown)(?=[A-Z][^;|>+]*\+)", r">\1;", s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("years", type=int, nargs="+")
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "ismir_all_papers_2000_2026.csv")
    a = ap.parse_args()

    base = pd.read_csv(a.seed)
    new = pd.concat([pd.read_csv(ROOT / f"data/ismir/ismir_{y}.csv").rename(columns={"Unnamed: 0": "conference_index"}) for y in a.years])
    df = pd.concat([base[~base["Year"].isin(a.years)], new], ignore_index=True)
    df = df.sort_values("Year", kind="stable").reset_index(drop=True)
    df["Authors with Affiliations"] = df["Authors with Affiliations"].map(clean_affiliations)
    un = pd.read_json(ROOT / "ismir_viz/original/data/UN_categorization.json").set_index("ISO Code")["Economic Category"].to_dict()
    first = df["Authors with Affiliations"].str.split(";").str[0].str.split("+").str[1].str.split("|").str[0].str.split(">")
    df["first_country"], df["first_aff_cat"] = first.str[1], first.str[2]
    df["first_aff_cat_UN"] = df["first_country"].map(un).fillna("Unknown")
    assert not df["Link"].duplicated().any() and df["Abstract"].str.len().min() > 30

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    enc = lambda x: model.encode(x, batch_size=64, normalize_embeddings=True)
    T, A = enc(df["Title"].tolist()), enc(df["Abstract"].tolist())
    M = T + A
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    np.savez_compressed(a.out.with_suffix(".embeddings.npz"), links=np.array(df["Link"].tolist(), dtype="U"), title=T.astype("float32"), abstract=A.astype("float32"))

    jobs = [(f"{n}_{m}_{d}d", X, m, d) for m in ("tsne", "umap") for d in (3, 2) for n, X in (("abstract", A), ("title", T))]
    jobs += [("atlas", M, "atlas", 2), ("space", M, "space", 8)]
    with ProcessPoolExecutor(max_workers=max(2, min(5, (os.cpu_count() or 4) // 2))) as ex:
        coords = dict(ex.map(project, jobs))
    np.savez_compressed(a.out.with_suffix(".coords.npz"), atlas=coords["atlas"], space=coords["space"])
    for name, Y in coords.items():
        if name not in ("atlas", "space"):
            df[name] = [str([round(float(v), 4) for v in row]) for row in Y]
    df.to_csv(a.out, index=False)
    print(len(df), "papers ->", a.out)
    print(df["Year"].value_counts().sort_index().tail(4).to_dict())


if __name__ == "__main__":
    main()
