"""
Baseline Model Training for PersonaSense v1
Multi-label Logistic Regression
"""

import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, f1_score

from data_split import prepare_data


# -----------------------------------------
# Train Baseline Model
# -----------------------------------------
def train_model():

    # 1️⃣ Get Train/Test Data
    X_train, X_test, y_train, y_test = prepare_data()

    # 2️⃣ Initialize Logistic Regression (Multi-label)
    base_model = LogisticRegression(max_iter=5000)
    model = MultiOutputClassifier(base_model)

    print("\n[INFO] Training baseline model...")
    model.fit(X_train, y_train)

    # 3️⃣ Save trained model
    joblib.dump(model, "models/baseline_model.pkl")
    print("[INFO] Baseline model saved to models/baseline_model.pkl")

    # 4️⃣ Predictions
    print("[INFO] Making predictions...")
    y_pred = model.predict(X_test)

    # 5️⃣ Evaluation
    print("\n========== Evaluation Results ==========\n")

    trait_names = ['EXT', 'NEU', 'AGR', 'CON', 'OPN']

    for i, trait in enumerate(trait_names):

        acc = accuracy_score(y_test[:, i], y_pred[:, i])
        f1 = f1_score(y_test[:, i], y_pred[:, i])

        print(f"{trait}")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")
        print("-" * 30)

    # Overall Micro F1
    overall_f1 = f1_score(y_test, y_pred, average='micro')

    print("\nOverall Micro F1-score:", round(overall_f1, 4))


# -----------------------------------------
# Main
# -----------------------------------------
if __name__ == "__main__":
    train_model()