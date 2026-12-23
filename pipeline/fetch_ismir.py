"""Import new ISMIR editions from Zenodo into data/ismir/ismir_<year>.csv.

    python pipeline/fetch_ismir.py 2025 17717337 --cache <dir>
    python pipeline/fetch_ismir.py 2026 25470105 --cache <dir>

Titles, authors, abstracts and DOIs come from the per-paper Zenodo records.
Zenodo has no affiliations, so those are read from the author block of each
paper in the full-proceedings PDF and coded with pipeline/institutions.csv.
Authors that cannot be resolved are listed at the end: add the institution to
institutions.csv, or the author to affiliation_overrides.json, and run again.
Output format is unchanged:  Author+Institution>ISO3>type|Institution>...;Author+...
"""
import argparse
import csv
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent
ROOT = HERE.parent
API = "https://zenodo.org/api/records"
MARK = "0-9♭♮♯†‡§⋆∗*,"


def norm(s):
    s = s.lower().replace("ß", "ss").replace("ø", "o").replace("ł", "l").replace("ı", "i")
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s))


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_records(year, cache):
    f = cache / f"records_{year}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = urllib.parse.quote(f"publication_date:[{year}-01-01 TO {year}-12-31]")
    recs, page = {}, 1
    while True:
        hits = json.loads(get(f"{API}?communities=ismir&q={q}&size=25&page={page}"))["hits"]
        recs.update({h["id"]: h for h in hits["hits"]})
        if page * 25 >= hits["total"]:
            break
        page += 1
        time.sleep(1)
    papers = [h for h in recs.values()
              if h["metadata"]["resource_type"].get("subtype") == "conferencepaper"
              and h["metadata"].get("meeting", {}).get("acronym") == f"ISMIR {year}"]
    papers.sort(key=lambda h: h["files"][0]["key"])
    f.write_text(json.dumps(papers, ensure_ascii=False))
    return papers


def fetch_pdf(year, record, cache):
    f = cache / f"{year}.pdf"
    if not f.exists():
        files = json.loads(get(f"{API}/{record}"))["files"]
        f.write_bytes(get(max(files, key=lambda x: x["size"])["links"]["self"]))
    return f


def author_blocks(papers, pdf):
    """First-page text above the abstract, for each paper."""
    cached = pdf.with_suffix(".pages.json")
    if not cached.exists():
        doc = pymupdf.open(pdf)
        cached.write_text(json.dumps([p.get_text() for p in doc], ensure_ascii=False))
    pages = {i: t for i, t in enumerate(json.loads(cached.read_text())) if re.search("abstract", t[:4000], re.I)}
    top = {i: (norm(t[:1200]), norm(t[:2500])) for i, t in pages.items()}
    for h in papers:
        key = norm(h["metadata"]["title"])[:45]
        names = [norm(c["name"].split()[-1]) for c in h["metadata"]["creators"]]

        def score(i):
            title, head = top[i]
            return (key in title) * 2 + sum(n in head for n in names) / len(names)
        best = max(pages, key=score)
        if score(best) < 0.8:
            yield h, ""
            continue
        t = pages.pop(best)
        m = re.search(r"\n\s*abstract\b", t, re.I)
        yield h, unicodedata.normalize("NFC", t[: m.start()] if m else t[:1500]).replace("ﬁ", "fi").replace("ﬂ", "fl")


def load_institutions():
    with open(HERE / "institutions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for n, r in enumerate(rows, 2):
        if None in r or not re.fullmatch(r"[A-Z]{3}|Unknown", r["iso"] or "") or r["type"] not in ("education", "company", "facility", "Unknown"):
            raise SystemExit(f"institutions.csv line {n}: malformed row (quote any field containing a comma): {r}")
    return [(re.compile(r["pattern"]), f"{r['name']}>{r['iso']}>{r['type']}") for r in rows]


def code(text, table):
    """All known institutions in a piece of text, in reading order."""
    found = []
    for rx, value in table:
        while m := rx.search(text):
            found.append((m.start(), value))
            text = text[: m.start()] + "\0" * (m.end() - m.start()) + text[m.end():]
    return list(dict.fromkeys(v for _, v in sorted(found)))


def locate(name, head):
    """Position of an author in the block, tolerant to initials and split accents."""
    if (p := head.find(name)) >= 0:
        return p, p + len(name)
    chars, idx = [], []
    for i, c in enumerate(head):
        for d in norm(c):
            chars.append(d)
            idx.append(i)
    flat, parts = "".join(chars), name.split()
    for cand in (name, parts[0] + parts[-1], parts[-1]):
        key, p = norm(cand), -1
        while key and (p := flat.find(key, p + 1)) >= 0:
            if idx[p] == 0 or not head[idx[p] - 1].isalpha():  # whole words: "Bo Yuan" is not "Boyuan"
                return idx[p], idx[p + len(key) - 1] + 1
    return None


def affiliations(authors, title, head, table):
    lines = [l for l in head.split("\n") if "@" not in l and "qual contribution" not in l]
    head = "\n".join(lines)
    # drop the title so that words in it are never taken for an author or institution
    want, seen = len(norm(title)), 0
    for i, c in enumerate(head):
        seen += len(norm(c))
        if seen >= want:
            head = head[i + 1:]
            break
    pos = {a: locate(a, head) for a in authors}
    placed = sorted((p, a) for a, p in pos.items() if p)
    if not placed:
        return {a: [] for a in authors}
    end = placed[-1][0][1]
    marks = {a: re.match(rf"[ ]?([{MARK} ]*)", head[p[1]:]).group(1) for p, a in placed}
    numbered = sum(bool(re.search(r"[0-9♭♮♯†‡§⋆]", m)) for m in marks.values())
    result = {}
    if numbered >= max(1, len(authors) / 2):
        tail = head[end:]
        tail = tail[re.match(rf"[{MARK} ]*", tail).end():]
        legend = {}
        for m in re.finditer(r"(?:^|(?<=[\s,;.]))([0-9]|[♭♮♯†‡§⋆])\s*(?=[A-ZÉ])(.*?)(?=(?:[\s,;](?:[0-9]|[♭♮♯†‡§⋆])\s*[A-ZÉ])|\Z)", "\n" + tail, re.S):
            legend.setdefault(m.group(1), code(m.group(2).replace("\n", " "), table))
        for a in authors:
            keys = re.findall(r"[0-9]|[♭♮♯†‡§⋆]", marks.get(a, ""))
            result[a] = list(dict.fromkeys(v for k in keys for v in legend.get(k, [])))
    else:
        # unnumbered: an author takes the first institution text that follows their name
        for j, (p, a) in enumerate(placed):
            result[a] = []
            for k in range(j, len(placed)):
                stop = placed[k + 1][0][0] if k + 1 < len(placed) else len(head)
                if got := code(head[placed[k][0][1]: stop].replace("\n", " "), table):
                    result[a] = got
                    break
    return {a: result.get(a, []) for a in authors}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("year", type=int)
    ap.add_argument("record", type=int, help="Zenodo id of the full proceedings")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "full_proceedings")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    papers = fetch_records(a.year, a.cache)
    pdf = fetch_pdf(a.year, a.record, a.cache)
    table = load_institutions()
    overrides = json.loads((HERE / "affiliation_overrides.json").read_text())
    rows, open_items = [], []
    for i, (h, head) in enumerate(author_blocks(papers, pdf)):
        md = h["metadata"]
        fix = overrides.get(md["doi"], {})
        rename = fix.get("rename", {})  # null drops a bogus creator
        authors = [rename.get(c["name"], c["name"]) for c in md["creators"]]
        authors = [re.sub(r"^([^,]+), (?!jr)(.+)$", r"\2 \1", n) for n in authors if n]
        authors = [" ".join(re.sub(r"[;+>|]", " ", n).split()) for n in authors if n]
        aff = affiliations(authors, md["title"], head, table)
        for name, text in fix.get("affiliation", {}).items():
            aff[name] = code(text, table)
        missing = [n for n in authors if not aff[n] and n not in fix.get("affiliation", {})]
        if missing:
            open_items.append((md["doi"], md["title"], missing, " / ".join(head.split("\n"))[-700:]))
        rows.append({
            "": i, "Authors": ";".join(authors), "Title": " ".join(md["title"].split()), "Year": a.year,
            "Link": f"https://doi.org/{md['doi']}",
            "Authors with Affiliations": ";".join(f"{n}+{'|'.join(aff[n]) or 'Unknown>Unknown>Unknown'}" for n in authors),
            "Abstract": " ".join(md["description"].split()),
        })
    out = ROOT / "data" / "ismir" / f"ismir_{a.year}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{a.year}: {len(rows)} papers -> {out.relative_to(ROOT)}; {len(open_items)} with unresolved authors")
    for doi, title, missing, head in open_items:
        print(f"\n{doi} {title}\n  unresolved: {missing}\n  block: {head}")


if __name__ == "__main__":
    main()
