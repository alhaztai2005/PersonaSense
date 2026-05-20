"""
Cross Validation for PersonaSense Baseline
5-Fold Cross Validation using Logistic Regression
"""

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score

from data_split import prepare_data


def run_cross_validation():

    print("\n[INFO] Preparing dataset...")

    # Get prepared features
    X_train, X_test, y_train, y_test = prepare_data()

    # Combine train and test sets
    X = np.vstack((X_train.toarray(), X_test.toarray()))
    y = np.vstack((y_train, y_test))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scores = []

    print("\n[INFO] Running 5-Fold Cross Validation...\n")

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        model = MultiOutputClassifier(
            LogisticRegression(max_iter=1000)
        )

        model.fit(X_tr, y_tr)

        y_pred = model.predict(X_te)

        micro_f1 = f1_score(y_te, y_pred, average="micro")

        scores.append(micro_f1)

        print(f"Fold {fold+1} Micro F1: {micro_f1:.4f}")

    print("\n--------------------------------")
    print("Average Micro F1:", round(np.mean(scores), 4))
    print("--------------------------------")


if __name__ == "__main__":
    run_cross_validation()