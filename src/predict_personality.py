"""
PersonaSense Advanced Prediction System
✔ Returns results (Streamlit compatible)
✔ Includes confidence + insights
"""

import joblib
import numpy as np
import re


# --------------------------------------------------
# Load Components
# --------------------------------------------------
def load_components():

    model = joblib.load("models/final_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    scaler = joblib.load("models/scaler.pkl")

    return model, vectorizer, scaler


# --------------------------------------------------
# Stylometric Features
# --------------------------------------------------
def extract_stylometric_features(text):

    words = text.split()
    sentences = re.split(r"[.!?]", text)

    total_words = len(words)
    unique_words = len(set(words))

    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    avg_sentence_length = total_words / max(len(sentences), 1)

    lexical_diversity = unique_words / total_words if total_words > 0 else 0

    return np.array([
        total_words,
        unique_words,
        avg_word_length,
        avg_sentence_length,
        lexical_diversity
    ]).reshape(1, -1)


# --------------------------------------------------
# Trait Interpretation
# --------------------------------------------------
def interpret_trait(value):
    return "High" if value == 1 else "Low"


# --------------------------------------------------
# Behavioral Insights
# --------------------------------------------------
def get_insight(trait, value):

    insights = {
        "EXT": {
            1: "You are social, outgoing, and enjoy interactions.",
            0: "You are more reserved and prefer solitude."
        },
        "NEU": {
            1: "You may experience emotional fluctuations and stress.",
            0: "You are emotionally stable and calm."
        },
        "AGR": {
            1: "You are cooperative, kind, and empathetic.",
            0: "You tend to be more analytical and independent."
        },
        "CON": {
            1: "You are organized, disciplined, and responsible.",
            0: "You are more flexible and spontaneous."
        },
        "OPN": {
            1: "You are creative, curious, and open to new ideas.",
            0: "You prefer routine and familiar experiences."
        }
    }

    return insights[trait][value]


# --------------------------------------------------
# Prediction Function (IMPORTANT FIX)
# --------------------------------------------------
def predict_personality(text):

    model, vectorizer, scaler = load_components()

    # TF-IDF
    text_tfidf = vectorizer.transform([text])

    # Stylometric
    style = extract_stylometric_features(text)
    style = scaler.transform(style)

    from scipy.sparse import hstack
    X = hstack([text_tfidf, style])

    prediction = model.predict(X)[0]

    traits = ["EXT", "NEU", "AGR", "CON", "OPN"]

    results = []

    for i, (trait, value) in enumerate(zip(traits, prediction)):

        label = interpret_trait(value)
        insight = get_insight(trait, value)

        try:
            confidence = model.estimators_[i].predict_proba(X)[0][value]
        except:
            confidence = None

        results.append({
            "trait": trait,
            "label": label,
            "confidence": confidence,
            "insight": insight
        })

    return results