"""Write the data files the website loads (ismir_viz/data and ismir_viz/original/data).

    python pipeline/export_site.py        (after pipeline/topics.py)
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from topics import TAXONOMY

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "ismir_all_papers_2000_2026.csv"
TOPICS = [t[1] for t in TAXONOMY]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.2f} MB")


# same list as extractNGrams() in ismir_viz/original/index.html
STOP = set("""and or the a an in on at to for of with that this from audio musical using model paper which results automatic
data based models approach modeling song system towards analysis method algorithm feature features""".split())


def ngrams(title):
    w = [x for x in re.sub(r"[^\w\s]", " ", title.lower()).split() if len(x) > 2 and x not in STOP]
    return Counter(" ".join(w[i:i + n]) for n in (2, 3) for i in range(len(w) - n + 1))


def ngram_trends(df, old):
    """Refresh the original view's trend file with its own formulas and n-gram list."""
    from scipy.stats import linregress
    grams = df["Title"].map(ngrams)
    years = sorted(df["Year"].unique())
    total = df.groupby("Year").size()
    out = {}
    for g in old["all_yearly_data"]:
        n = grams.map(lambda c: c[g]).groupby(df["Year"]).sum()
        pct = [100 * n[y] / total[y] for y in years]
        r = linregress([int(y) for y in years], pct)
        r2 = r.rvalue ** 2
        out[g] = dict(slope=r.slope, intercept=r.intercept, r_squared=r2, p_value=r.pvalue, std_error=r.stderr,
                      overall_count=int(n.sum()), overall_avg_freq=float(np.mean(pct)), recent_avg_freq=float(np.mean(pct[-5:])),
                      years_analyzed=len(years), trend_strength=r.slope * r2, confidence=1 - r.pvalue,
                      yearly_data={str(y): float(p) for y, p in zip(years, pct)})
    up = sorted((g for g in out if out[g]["slope"] > 0), key=lambda g: -out[g]["slope"])[:60]
    freq = sorted(out, key=lambda g: -out[g]["overall_count"])[:60]
    return dict(recent_trends=up, overall_frequency=freq, trend_analysis_detailed={g: out[g] for g in up}, all_yearly_data=out,
                positive_trends=up, negative_trends=[], generation_timestamp=pd.Timestamp.now().isoformat(),
                methodology=old["methodology"], stats=dict(old["stats"], total_ngrams_analyzed=len(out)))


def main():
    df = pd.read_csv(SRC)
    emb = np.load(SRC.with_suffix(".embeddings.npz"))
    xy = np.load(SRC.with_suffix(".coords.npz"))
    assert (emb["links"] == df["Link"].values).all()
    M = emb["title"] + emb["abstract"]
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    lab = pd.read_csv(ROOT / "data" / "topics.csv", keep_default_na=False).set_index("Link").reindex(df["Link"])
    assert lab["topic"].notna().all(), "papers without a topic: run pipeline/topics.py"
    topic = lab["topic"].reset_index(drop=True)
    tops = [[TOPICS.index(t) for t in [m, *filter(None, a.split("|"))]] for m, a in zip(lab["topic"], lab["also"])]
    areas = []
    for k, (area, _, official, *_) in enumerate(TAXONOMY):
        if not areas or areas[-1][0] != area:
            areas.append([area, []])
        areas[-1][1].append(k)

    sim = M @ M.T
    np.fill_diagonal(sim, -1)
    near = np.argsort(-sim, axis=1)[:, :6]
    A = xy["atlas"]
    A = (A - A.min(0)) / (A.max(0) - A.min(0)).max()

    un = json.loads((ROOT / "ismir_viz/original/data/UN_categorization.json").read_text())
    short = {"USA": "United States", "GBR": "United Kingdom", "NLD": "Netherlands", "KOR": "South Korea", "TWN": "Taiwan",
             "HKG": "Hong Kong", "VEN": "Venezuela", "IRN": "Iran", "RUS": "Russia", "ARE": "United Arab Emirates", "CZE": "Czechia"}
    econ = {"Developed economies": 0, "Developing economies": 1, "Economies in transition": 2}
    inst, papers = {}, []
    for i, r in df.iterrows():
        people = []
        for p in r["Authors with Affiliations"].split(";"):
            name, _, affs = p.partition("+")
            people.append([" ".join(name.split()), [inst.setdefault(tuple(x.strip() for x in a.split(">")), len(inst)) for a in affs.split("|")]])
        papers.append([" ".join(str(r["Title"]).split()).rstrip("."), int(r["Year"]), r["Link"].removeprefix("https://doi.org/"), people,
                       tops[i], round(float(A[i, 0]), 4), round(1 - float(A[i, 1]), 4), near[i].tolist()])
    used = {k[1] for k in inst} - {"Unknown"}
    def region(u):
        if "Europe" in u["Location 1"]:
            return "Europe"
        if u["Location 1"] in ("Asia", "Latin America"):
            return u["Location 2"]
        return {"Commonwealth of Independent States and Georgia": "Eastern Europe and Central Asia",
                "Developed Asia and Pacific": "Japan, Australia and New Zealand",
                "Northern America": "Northern America"}.get(u["Location 1"], u["Location 1"])

    name = lambda u: short.get(u["ISO Code"], re.sub(r" \(.*", "", u["Country"]))
    countries = {u["ISO Code"]: [name(u), econ[u["Economic Category"]], region(u)] for u in un if u["ISO Code"] in used}
    absent = sorted([name(u), region(u)] for u in un if u["ISO Code"] and u["ISO Code"] not in used)
    assert used == set(countries), used - set(countries)
    # the papers closest to the middle of each topic
    central = []
    for t in TOPICS:
        idx = np.where(topic.values == t)[0]
        mid = M[idx].mean(0)
        central.append(idx[np.argsort(-(M[idx] @ mid))[:5]].tolist())
    # introductions appear on the site only once marked "yes" in the approved column
    f, guides = ROOT / "review" / "topic_guides.csv", {}
    if f.exists():
        with open(f, encoding="utf-8-sig") as h:
            guides = {g["topic"]: [g["introduction"], g["key_terms"]] for g in csv.DictReader(h) if g["approved"].strip().lower() == "yes"}
    assert set(guides) <= set(TOPICS), set(guides) - set(TOPICS)
    print(len(guides), "of", len(TOPICS), "topic introductions approved")
    dump(ROOT / "ismir_viz/data/papers.json", dict(areas=areas, official=[t[2] for t in TAXONOMY], central=central, guides=guides, absent=absent, topics=TOPICS, institutions=[list(k) for k in inst], countries=countries, papers=papers))
    dump(ROOT / "ismir_viz/data/abstracts.json", [" ".join(str(x).split()) for x in df["Abstract"]])

    original = ROOT / "ismir_viz/original/data"
    dump(original / "ismir_all_papers.json", json.loads(df.drop(columns=["conference_index"]).to_json(orient="records", force_ascii=False)))
    seed = original / "ngram_trends.json"
    dump(seed, ngram_trends(df, json.loads(seed.read_text())))


if __name__ == "__main__":
    main()
