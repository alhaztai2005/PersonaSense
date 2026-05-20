"""
Train/Test Split + Feature Preparation
TF-IDF + Stylometric + LIWC + GloVe
"""

import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from scipy.sparse import hstack

from features.liwc_features import load_liwc_dictionary, extract_liwc_features
from features.embedding_features import load_glove_embeddings, get_embedding_features


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
def load_data(path="data/essays_preprocessed.csv"):
    return pd.read_csv(path)


# --------------------------------------------------
# Stylometric Features
# --------------------------------------------------
def extract_stylometric_features(texts):

    features = []

    for text in texts:

        words = text.split()
        sentences = re.split(r"[.!?]", text)

        total_words = len(words)
        unique_words = len(set(words))

        avg_word_length = np.mean([len(w) for w in words]) if words else 0

        avg_sentence_length = total_words / max(len(sentences), 1)

        lexical_diversity = unique_words / total_words if total_words > 0 else 0

        features.append([
            total_words,
            unique_words,
            avg_word_length,
            avg_sentence_length,
            lexical_diversity
        ])

    return np.array(features)


# --------------------------------------------------
# Prepare Data
# --------------------------------------------------
def prepare_data(test_size=0.2, random_state=42):

    df = load_data()

    X_text = df["clean_text"].values
    y = df[["EXT", "NEU", "AGR", "CON", "OPN"]].values

    # -----------------------------
    # Train Test Split
    # -----------------------------
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=test_size,
        random_state=random_state
    )

    print("[INFO] Train size:", len(X_train_text))
    print("[INFO] Test size:", len(X_test_text))

    # -----------------------------
    # TF-IDF
    # -----------------------------
    print("[INFO] Extracting TF-IDF features...")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        stop_words=None
    )

    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # -----------------------------
    # Stylometric
    # -----------------------------
    print("[INFO] Extracting stylometric features...")

    scaler = StandardScaler()

    X_train_style = scaler.fit_transform(
    extract_stylometric_features(X_train_text)
)

    X_test_style = scaler.transform(
    extract_stylometric_features(X_test_text)
)

    # -----------------------------
    # LIWC
    # -----------------------------
    print("[INFO] Loading LIWC dictionary...")

    category_map, exact_dict, wildcard_dict = load_liwc_dictionary("resources/LIWC2015.txt")
    print("[INFO] Extracting LIWC features...")

    X_train_liwc = extract_liwc_features(
    X_train_text,
    category_map,
    exact_dict,
    wildcard_dict
)

    X_test_liwc = extract_liwc_features(
    X_test_text,
    category_map,
    exact_dict,
    wildcard_dict
)

    # -----------------------------
    # GloVe Embeddings
    # -----------------------------
    print("[INFO] Loading GloVe embeddings...")

    embeddings = load_glove_embeddings(
        "resources/embeddings/glove.6B.100d.txt"
    )

    print("[INFO] Extracting embedding features...")

    X_train_embed = get_embedding_features(X_train_text, embeddings)
    X_test_embed = get_embedding_features(X_test_text, embeddings)

    # -----------------------------
    # Combine Features
    # -----------------------------
    print("[INFO] Combining feature matrices...")

    X_train = hstack([
        X_train_tfidf,
        X_train_style,
        X_train_liwc,
        X_train_embed
    ])

    X_test = hstack([
        X_test_tfidf,
        X_test_style,
        X_test_liwc,
        X_test_embed
    ])

    print("\n[SUCCESS] Feature preparation completed")

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    return X_train, X_test, y_train, y_test