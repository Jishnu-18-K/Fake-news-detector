import re
import string
import argparse
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_CSV = "news_dataset.csv"


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def summarize_text(text: str, max_sentences: int = 3) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s for s in sentences if len(s.split()) > 3]
    if not sentences:
        return text

    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return text

    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    sentence_scores = []
    for sent in sentences:
        cleaned_sent = clean_text(sent)
        sent_words = cleaned_sent.split()
        if not sent_words:
            continue
        score = sum(freq.get(w, 0) for w in sent_words) / len(sent_words)
        sentence_scores.append((score, sent))

    if not sentence_scores:
        return text

    sentence_scores.sort(reverse=True, key=lambda x: x[0])
    selected = [s for _, s in sentence_scores[:max_sentences]]
    return " ".join(selected)


def load_dataset() -> Tuple[pd.Series, pd.Series]:
    df = pd.read_csv(DATASET_CSV)
    possible_text_cols = ["text", "content", "article", "body"]
    possible_label_cols = ["label", "category", "target", "class"]

    text_col = next((c for c in possible_text_cols if c in df.columns), None)
    label_col = next((c for c in possible_label_cols if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(
            f"Dataset must contain a text column {possible_text_cols} "
            f"and label column {possible_label_cols}. Found columns: {list(df.columns)}"
        )

    X = df[text_col].fillna("")
    y = df[label_col].astype(str).str.upper()
    return X, y


def build_vectorizer(X: pd.Series) -> TfidfVectorizer:
    tfidf = TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )
    tfidf.fit(X)
    return tfidf


def prepare_matrices():
    print(f"Loading dataset from {DATASET_CSV} ...")
    X, y = load_dataset()

    print("Building TF-IDF vectorizer...")
    vectorizer = build_vectorizer(X)

    print("Vectorizing dataset...")
    X_vec = vectorizer.transform(X)

    real_indices = np.where(y == "REAL")[0]
    fake_indices = np.where(y == "FAKE")[0]

    X_real = X_vec[real_indices] if len(real_indices) > 0 else None
    X_fake = X_vec[fake_indices] if len(fake_indices) > 0 else None

    print(f"REAL examples: {len(real_indices)}, FAKE examples: {len(fake_indices)}")

    return vectorizer, X_real, X_fake


def classify_article(
    vectorizer: TfidfVectorizer,
    X_real,
    X_fake,
    article_text: str,
    sim_threshold: float = 0.3
):
    article_vec = vectorizer.transform([article_text])

    max_real_sim = 0.0
    max_fake_sim = 0.0

    if X_real is not None and X_real.shape[0] > 0:
        sims_real = cosine_similarity(article_vec, X_real)[0]
        max_real_sim = float(np.max(sims_real))

    if X_fake is not None and X_fake.shape[0] > 0:
        sims_fake = cosine_similarity(article_vec, X_fake)[0]
        max_fake_sim = float(np.max(sims_fake))

    if max_real_sim >= max_fake_sim and max_real_sim >= sim_threshold:
        label = "REAL"
        confidence = max_real_sim
    else:
        label = "FAKE"
        confidence = max(max_real_sim, max_fake_sim)

    return label, confidence, max_real_sim, max_fake_sim


def explain_prediction(
    label: str,
    confidence: float,
    max_real_sim: float,
    max_fake_sim: float,
    sim_threshold: float
) -> str:
    label_str = "FAKE / misleading" if label == "FAKE" else "REAL / likely credible"
    confidence_pct = confidence * 100.0

    explanation = (
        f"The article is classified as: {label_str} "
        f"(similarity score: {confidence_pct:.1f}%).\n"
        f"Similarity to REAL examples in dataset: {max_real_sim:.3f}\n"
        f"Similarity to FAKE examples in dataset: {max_fake_sim:.3f}\n"
        f"Rule used:\n"
        f"- If similarity to REAL examples is at least {sim_threshold:.2f} "
        f"and not lower than similarity to FAKE, the article is considered REAL.\n"
        f"- Otherwise, it is considered FAKE.\n"
        f"This means texts similar to REAL news in the dataset are marked REAL, "
        f"and very different or unclear texts are marked FAKE."
    )
    return explanation


def main():
    parser = argparse.ArgumentParser(
        description="Fake News Detector for Students (similarity-based)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Minimum similarity to REAL examples to be considered REAL (default: 0.3)."
    )
    args = parser.parse_args()
    sim_threshold = args.threshold

    vectorizer, X_real, X_fake = prepare_matrices()

    print("\n--- Fake News Detector for Students ---")
    print("Paste an article (or several paragraphs).")
    print("When you are done, press ENTER, then Ctrl+Z (Windows) and ENTER.\n")

    print("Please paste the article text below:\n")
    try:
        article_text = ""
        while True:
            line = input()
            article_text += line + "\n"
    except EOFError:
        article_text = article_text.strip()

    if not article_text:
        print("No article text provided. Exiting.")
        return

    label, confidence, max_real_sim, max_fake_sim = classify_article(
        vectorizer, X_real, X_fake, article_text, sim_threshold=sim_threshold
    )
    summary = summarize_text(article_text, max_sentences=3)
    explanation = explain_prediction(
        label, confidence, max_real_sim, max_fake_sim, sim_threshold
    )

    print("\n===============================")
    print("PREDICTION")
    print("===============================")
    print(f"Label: {label}")
    print(f"Similarity-based confidence: {confidence * 100:.1f}%")

    print("\n===============================")
    print("SUMMARY (for students)")
    print("===============================")
    print(summary)

    print("\n===============================")
    print("CREDIBILITY EXPLANATION")
    print("===============================")
    print(explanation)


if __name__ == "__main__":
    main()