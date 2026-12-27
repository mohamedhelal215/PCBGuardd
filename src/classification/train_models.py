"""Compare SVM, Random Forest and XGBoost, and run the feature ablation.

Choices are made with 5-fold cross-validation on trainval, grouped by image.
The official test split is only used to report the final scores.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classification.xgb_model import NamedXGBClassifier

FEATURE_SETS = {
    "shape": ("shape_",),
    "texture": ("tex_",),
    "shape+texture": ("shape_", "tex_"),
    "shape+texture+context": ("shape_", "tex_", "ctx_"),
    "shape+texture+context+edge": ("shape_", "tex_", "ctx_", "edge_"),
}


def build(name, params):
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", **params))
    if name == "RandomForest":
        return RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    return NamedXGBClassifier(**params)


GRIDS = {
    "SVM": {"C": [3, 10, 30], "gamma": ["scale"]},
    "RandomForest": {"n_estimators": [100, 300], "max_features": ["sqrt"]},
    # XGBoost is the slow one: expect a long run on a laptop
    "XGBoost": {"n_estimators": [200], "max_depth": [4, 6], "learning_rate": [0.1]},
}


def cv_f1(name, params, X, y, groups):
    scores = []
    for tr, va in GroupKFold(5).split(X, y, groups):
        model = build(name, params).fit(X.iloc[tr], y.iloc[tr])
        scores.append(f1_score(y.iloc[va], model.predict(X.iloc[va]), average="macro"))
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results")
    args = ap.parse_args()
    train = pd.read_csv(f"{args.features}/features_trainval.csv")
    test = pd.read_csv(f"{args.features}/features_test.csv")
    y, y_test, groups = train["label"], test["label"], train["image"]
    columns = {k: [c for c in train.columns if c.startswith(v)] for k, v in FEATURE_SETS.items()}

    # 1) tune each model on the original feature set
    base = columns["shape+texture+context"]
    best_params = {}
    for name, grid in GRIDS.items():
        scored = [(cv_f1(name, p, train[base].fillna(0), y, groups), p) for p in ParameterGrid(grid)]
        best_params[name] = max(scored, key=lambda s: s[0])[1]
        print("tuned", name, best_params[name], flush=True)

    # 2) ablation: every model on every feature set
    rows = []
    for name, params in best_params.items():
        for set_name, cols in columns.items():
            X, X_test = train[cols].fillna(0), test[cols].fillna(0)
            pred = build(name, params).fit(X, y).predict(X_test)
            rows.append({
                "model": name, "features": set_name, "n_features": len(cols),
                "cv_macro_f1": cv_f1(name, params, X, y, groups),
                "test_accuracy": accuracy_score(y_test, pred),
                "test_precision": precision_score(y_test, pred, average="macro"),
                "test_recall": recall_score(y_test, pred, average="macro"),
                "test_macro_f1": f1_score(y_test, pred, average="macro"),
            })
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(f"{args.features}/ablation.csv", index=False)

    # 3) save the best feature set of each model for the app
    best = table.loc[table.groupby("model")["cv_macro_f1"].idxmax()]
    best.to_csv(f"{args.features}/model_comparison.csv", index=False)
    print(best.to_string(index=False))
    for _, row in best.iterrows():
        name, cols = row["model"], columns[row["features"]]
        model = build(name, best_params[name])
        if name == "SVM":  # probabilities for the confidence column in the app
            model = CalibratedClassifierCV(model, ensemble=False)
        model.fit(train[cols].fillna(0), y)
        short = {"SVM": "svm", "RandomForest": "rf_v2", "XGBoost": "xgb"}[name]
        joblib.dump(model, f"models/pcb_{short}_model.joblib", compress=3)
        labels = sorted(y.unique())
        matrix = confusion_matrix(y_test, model.predict(test[cols].fillna(0)), labels=labels)
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(f"{args.features}/confusion_{short}.csv")
    winner = best.loc[best["cv_macro_f1"].idxmax(), "model"]
    Path("models/best.txt").write_text(winner)
    print("BEST (by cross-validation):", winner, best_params)


if __name__ == "__main__":
    main()
