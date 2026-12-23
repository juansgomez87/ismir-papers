# ISMIR conference analysis

This repository contains code to analyze data from ISMIR conferences.

### Installation 
Install the required dependencies:
```
python3 -m venv .venv
pip install -r requirements.txt
touch .env
```
Complete the .env file with the following keys:
```
OPENAI_API_KEY=xxx
```
To scrape data from ISMIR/Zenodo (edit source code to add websites to scrape from):
```
python zenodo_scraper.py
```
To produce topics based on sentence embeddings:
```
python topic_papers.py
```

### Adding a new ISMIR edition to the website
`pipeline/` replaces the Selenium and OpenAI steps above for 2025 onwards. It needs no API key.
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
