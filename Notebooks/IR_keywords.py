#!/usr/bin/env python
# build_topic_keywords_fixed.py
"""Extract per-topic keyword lists from a Yahoo-style CSV."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from tqdm import tqdm

TRAIN_CSV = Path(__file__).resolve().parent / "../../dataset/preprocessed_data/trainset.csv"

OUTDIR = Path(__file__).resolve().parent / "keywords"

TOPK   = 40      # number of tokens to keep per topic
MIN_DF = 5       # ignore tokens that appear in < 5 documents
MAX_DF = 0.8     # ignore tokens in > 80 % of documents

TITLE_COL   = "questionTitle"
CONTENT_COL = "questionContent"
ANSWER_COL  = "BestAnswer"
LABEL_COL   = "label"

CLASS_NAMES = [
    "Society & Culture", "Science & Mathematics", "Health",
    "Education & Reference", "Computers & Internet", "Sports",
    "Business & Finance", "Entertainment & Music",
    "Family & Relationships", "Politics & Government",
]
# ───────────────────────────────────────────────────────────────────

URL_RE = re.compile(r"https?://\S+|www\.\S+")


def prep_spacy():
    """Load a minimal spaCy pipeline (tokeniser + lemmatiser)."""
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    nlp.max_length = 2_000_000  # safeguard for very long rows
    return nlp


def clean_docs(texts, nlp):
    """Lower-case, lemmatise, drop stop-words & punctuation."""
    cleaned = []
    for doc in tqdm(nlp.pipe(texts, batch_size=1000),
                    total=len(texts), desc="lemmatising"):
        cleaned.append(" ".join(
            tok.lemma_ for tok in doc
            if tok.is_alpha and not tok.is_stop and len(tok) > 2
        ))
    return cleaned


def main():
    print(f"Reading CSV: {TRAIN_CSV}", file=sys.stderr)
    df = pd.read_csv(
        TRAIN_CSV,
        usecols=[TITLE_COL, CONTENT_COL, ANSWER_COL, LABEL_COL],
    )

    nlp = prep_spacy()

    texts_raw = (
        df[TITLE_COL].fillna("").astype(str)
        + " "
        + df[CONTENT_COL].fillna("").astype(str)
        + " "
        + df[ANSWER_COL].fillna("").astype(str)
    ).tolist()

    print("Cleaning and lemmatising …", file=sys.stderr)
    texts = clean_docs(texts_raw, nlp)

    # Convert labels to 0-based indices 0‥9 so they
    # align with CLASS_NAMES and Python indexing.
    labels = df[LABEL_COL].astype(int).to_numpy() - 1

    print("Building TF–IDF matrix …", file=sys.stderr)
    vec = TfidfVectorizer(
        min_df=MIN_DF,
        max_df=MAX_DF,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    X = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())

    print("Scoring χ² for each topic …", file=sys.stderr)
    keywords = {}
    for cid in range(len(CLASS_NAMES)):
        chi2_scores, _ = chi2(X, labels == cid)
        top = np.argsort(chi2_scores)[::-1][:TOPK]
        keywords[cid] = vocab[top].tolist()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    txt_file = OUTDIR / "yahoo_keywords.txt"
    json_file = OUTDIR / "yahoo_keywords.json"

    print(f"Writing {txt_file}", file=sys.stderr)
    with txt_file.open("w", encoding="utf-8") as ft:
        for cid, name in enumerate(CLASS_NAMES):
            ft.write(f"{name}:\n")
            ft.write("  " + ", ".join(keywords[cid]) + "\n\n")

    print(f"Writing {json_file}", file=sys.stderr)
    with json_file.open("w", encoding="utf-8") as fj:
        json.dump(
            {CLASS_NAMES[c]: keywords[c] for c in range(10)},
            fj,
            indent=2,
            ensure_ascii=False,
        )

    print("Fine", file=sys.stderr)


if __name__ == "__main__":
    main()
