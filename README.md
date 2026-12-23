# Beyond a Western Center of Music Information Retrieval

This repository contains the code and data accompanying our TISMIR paper analyzing 25 years of ISMIR conference proceedings (2000–2024), with a focus on authorship, affiliation, and geographic representation.

- **Paper:** [Transactions of the International Society for Music Information Retrieval (TISMIR), 8(1), 372–387](https://transactions.ismir.net/articles/10.5334/tismir.265) — DOI: [10.5334/tismir.265](https://doi.org/10.5334/tismir.265)
- **Dataset (ISMIR25Meta):** [Stanford Digital Repository](https://doi.org/10.25740/kj305rf9254) — DOI: [10.25740/kj305rf9254](https://doi.org/10.25740/kj305rf9254)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you plan to re-run the abstract extraction or topic modeling steps, create a `.env` file with your OpenAI API key:

```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```

## Usage

Re-scrape proceedings metadata from ISMIR/Zenodo (edit the source to choose which years to scrape):

```bash
python zenodo_scraper.py
```

Generate topics from sentence embeddings of titles and abstracts:

```bash
python topic_papers.py
```

Reproduce the figures and statistics from the paper:

```bash
jupyter notebook data_analysis.ipynb
```


## ISMIRviz website

[ISMIRviz](https://ccrma.stanford.edu/~jsgomezc/ismir25viz/) is an interactive map of every ISMIR paper, updated yearly. It now covers 2000–2026. The paper and the ISMIR25Meta dataset cover 2000–2024 and are not changed by these updates.

### Adding a new ISMIR edition

`pipeline/` replaces the scraping and OpenAI steps above for 2025 onwards. It needs no API key.
```
pip install pymupdf pandas scikit-learn umap-learn sentence-transformers scipy

# 1. Per-paper metadata from Zenodo + affiliations from the proceedings PDF -> data/ismir/ismir_<year>.csv
python pipeline/fetch_ismir.py 2026 25470105      # year, Zenodo id of the full proceedings

# 2. Merge, embed and project -> data/ismir_all_papers_2000_2026.csv
python pipeline/build_dataset.py 2026 --seed data/ismir_all_papers_2000_2026.csv

# 3. Label topics (based on the ISMIR 2026 subject areas) -> data/topics.csv
python pipeline/topics.py

# 4. Write the files the website loads
python pipeline/export_site.py

# Preview at http://localhost:8000
python -m http.server -d ismir_viz
```
Step 1 lists authors it could not resolve. Add their institution to `pipeline/institutions.csv`, or the author to
`pipeline/affiliation_overrides.json`, and run it again. It cannot detect a wrong match, so read through the CSV as well.

`ismir_viz/` is the whole website: upload its contents as they are. `ismir_viz/original/` is the Original ISMIR25Viz with the new data;
its year limits are written into `ismir_viz/original/index.html` and need changing for each new edition.

Topics are assigned by a program from titles and abstracts, so some are wrong. Step 2 also writes `.npz` files that
steps 3 and 4 need. They are not in the repository: run step 2 to create them.

## Citation

### Paper

```bibtex
@article{GomezCanon2025TISMIR,
  author  = {G\'omez-Ca\~n\'on, Juan Sebasti\'an and Siavichay, Erick and Cavdir, Doga Buse and Kaneshiro, Blair and Porcaro, Lorenzo},
  title   = {Beyond a {W}estern {C}enter of {M}usic {I}nformation {R}etrieval: {A} {B}ibliometric {A}nalysis of the {F}irst 25 {Y}ears of {ISMIR} {A}uthorship},
  journal = {Transactions of the International Society for Music Information Retrieval},
  volume  = {8},
  number  = {1},
  pages   = {372--387},
  year    = {2025},
  doi     = {10.5334/tismir.265}
}
```

### Dataset

```bibtex
@dataset{GomezCanon2025_ISMIR25Meta,
  author    = {G\'omez-Ca\~n\'on, Juan Sebasti\'an and Siavichay, Erick and Cavdir, Doga Buse and Kaneshiro, Blair and Porcaro, Lorenzo},
  title     = {{ISMIR25Meta} {D}ataset},
  year      = {2025},
  publisher = {Stanford Digital Repository},
  doi       = {10.25740/kj305rf9254},
  url       = {https://doi.org/10.25740/kj305rf9254}
}
```

## Dataset

The full dataset is available at the [Stanford Digital Repository](https://doi.org/10.25740/kj305rf9254). A working copy is included in this repository at `data/ismir_all_papers.csv` (2,458 papers from ISMIR 2000–2024).

Each row corresponds to a single paper, with columns including:

| Column | Description |
| --- | --- |
| `conference_index` | Conference identifier (year) |
| `Authors` | Author list |
| `Title` | Paper title |
| `Year` | Publication year |
| `Link` | URL to the paper |
| `Authors with Affiliations` | Authors paired with their institutional affiliations |
| `Abstract` | Paper abstract |
| `first_country` | Country of the first author's affiliation |
| `first_aff_cat` | Affiliation category of the first author |
| `first_aff_cat_UN` | UN regional categorization of the first author's affiliation |
| `title_tsne_2d` / `title_tsne_3d` | t-SNE embeddings of titles |
| `abstract_tsne_2d` / `abstract_tsne_3d` | t-SNE embeddings of abstracts |
| `title_umap_2d` / `title_umap_3d` | UMAP embeddings of titles |
| `abstract_umap_2d` / `abstract_umap_3d` | UMAP embeddings of abstracts |

Per-conference CSV files are also provided in `data/ismir/`.

## Repository structure

```
.
├── data/
│   ├── ismir_all_papers.csv      # Consolidated dataset (all years)
│   ├── ismir_all_papers_2000_2026.csv  # Dataset extended with 2025 and 2026 (used by ISMIRviz)
│   ├── topics.csv                # Topic labels used by ISMIRviz
│   ├── ismir/                    # Per-year CSVs (2000–2026)
│   └── UN_categorization.csv     # UN regional categorization mapping
├── figs/                         # Figures used in the paper
├── ismir_viz/                    # The ISMIRviz website
├── pipeline/                     # Code that updates ISMIRviz each year
├── zenodo_scraper.py             # Scrapes ISMIR/Zenodo metadata
├── topic_papers.py               # Topic modeling from sentence embeddings
├── data_analysis.ipynb           # Main analysis notebook (figures and stats)
└── requirements.txt
```

## License

The code in this repository is released under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license](https://creativecommons.org/licenses/by-nc/4.0/). The dataset is distributed under the terms specified in the [Stanford Digital Repository deposit](https://doi.org/10.25740/kj305rf9254).
