"""
Final Model Training for PersonaSense
Uses best configuration:
TF-IDF + Stylometric (Scaled) + Logistic Regression
"""

import pandas as pd
import numpy as np
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score


# --------------------------------------------------
# Load Data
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
# Train Final Model
# --------------------------------------------------
def train_final_model():

    print("[INFO] Loading data...")

    df = load_data()

    X_text = df["clean_text"].values
    y = df[["EXT", "NEU", "AGR", "CON", "OPN"]].values

    # -----------------------------
    # Train/Test Split
    # -----------------------------
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42
    )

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
    # Stylometric (Scaled)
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
    # Combine Features
    # -----------------------------
    from scipy.sparse import hstack

    X_train = hstack([X_train_tfidf, X_train_style])
    X_test = hstack([X_test_tfidf, X_test_style])

    print("[INFO] Training final model...")

    model = MultiOutputClassifier(
        LogisticRegression(max_iter=5000)
    )

    model.fit(X_train, y_train)

    # -----------------------------
    # Evaluation
    # -----------------------------
    y_pred = model.predict(X_test)

    micro_f1 = f1_score(y_test, y_pred, average="micro")

    print("\n[SUCCESS] Final Model Trained")
    print("Micro F1-score:", round(micro_f1, 4))

    # -----------------------------
    # Save Model + Objects
    # -----------------------------
    joblib.dump(model, "models/final_model.pkl")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("[INFO] Model and components saved successfully")


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    train_final_model()