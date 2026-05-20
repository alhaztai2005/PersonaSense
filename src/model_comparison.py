"""
Model Comparison for PersonaSense
Compare multiple ML algorithms for Big Five prediction
"""

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score

from data_split import prepare_data


def evaluate_model(model, X_train, X_test, y_train, y_test, name):

    print(f"\n========== {name} ==========")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    trait_names = ["EXT", "NEU", "AGR", "CON", "OPN"]

    for i, trait in enumerate(trait_names):

        f1 = f1_score(y_test[:, i], y_pred[:, i])

        print(f"{trait} F1-score: {f1:.4f}")

    micro_f1 = f1_score(y_test, y_pred, average="micro")

    print(f"\n{name} Overall Micro F1-score: {micro_f1:.4f}")

    return micro_f1


def run_model_comparison():

    print("\n[INFO] Preparing data...")

    X_train, X_test, y_train, y_test = prepare_data()

    results = {}

    # --------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------

    lr_model = MultiOutputClassifier(
        LogisticRegression(max_iter=5000)
    )

    results["Logistic Regression"] = evaluate_model(
        lr_model,
        X_train,
        X_test,
        y_train,
        y_test,
        "Logistic Regression"
    )

    # --------------------------------------------------
    # Support Vector Machine
    # --------------------------------------------------

    svm_model = MultiOutputClassifier(
        LinearSVC()
    )

    results["SVM"] = evaluate_model(
        svm_model,
        X_train,
        X_test,
        y_train,
        y_test,
        "Support Vector Machine"
    )

    # --------------------------------------------------
    # Random Forest
    # --------------------------------------------------

    rf_model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=42
        )
    )

    results["Random Forest"] = evaluate_model(
        rf_model,
        X_train,
        X_test,
        y_train,
        y_test,
        "Random Forest"
    )

    # --------------------------------------------------
    # Final Comparison
    # --------------------------------------------------

    print("\n========== FINAL MODEL COMPARISON ==========")

    for model_name, score in results.items():
        print(f"{model_name}: Micro F1 = {score:.4f}")

    best_model = max(results, key=results.get)

    print(f"\nBest Model: {best_model}")


if __name__ == "__main__":
    run_model_comparison()