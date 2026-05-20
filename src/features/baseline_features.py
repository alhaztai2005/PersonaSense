"""
Baseline Feature Extraction for PersonaSense v1
Hybrid: TF-IDF + Stylometric Features
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack



# Load Preprocessed Dataset

def load_data(path="data/essays_preprocessed.csv"):
    df = pd.read_csv(path)
    return df



# Linguistic Feature Extraction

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



# TF-IDF Feature Extraction

def extract_tfidf_features(texts, max_features=10000):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        stop_words=None
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    return tfidf_matrix, vectorizer



# Build Hybrid Feature Matrix

def build_feature_matrix(df):
    texts = df['clean_text'].values

    print("[INFO] Extracting TF-IDF features...")
    tfidf_matrix, vectorizer = extract_tfidf_features(texts)

    print("[INFO] Extracting stylometric features...")
    style_features = extract_stylometric_features(texts)

    print("[INFO] Combining features...")
    X = hstack([tfidf_matrix, style_features])

    return X, vectorizer



# Main

if __name__ == "__main__":
    df = load_data()
    X, vectorizer = build_feature_matrix(df)

    print("\n[SUCCESS] Baseline feature extraction completed.")
    print("Feature matrix shape:", X.shape)
