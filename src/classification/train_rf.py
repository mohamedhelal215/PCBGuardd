"""Train the Random Forest on the official DeepPCB trainval split, test on the official test split."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Box position is not a property of the defect, so it is not used as a feature.
NON_FEATURES = ["image", "label", "x1", "y1", "x2", "y2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results")
    ap.add_argument("--model", default="models/pcb_rf_model.joblib")
    args = ap.parse_args()

    train = pd.read_csv(f"{args.features}/features_trainval.csv")
    test = pd.read_csv(f"{args.features}/features_test.csv")
    cols = [c for c in train.columns
            if c not in NON_FEATURES and not c.startswith("edge_")]

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train[cols].fillna(0), train["label"])
    pred = model.predict(test[cols].fillna(0))

    print("Macro F1 (ground-truth boxes):", round(f1_score(test["label"], pred, average="macro"), 4))
    print(classification_report(test["label"], pred, digits=3))
    print(model.classes_)
    print(confusion_matrix(test["label"], pred, labels=model.classes_))

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model, compress=3)


if __name__ == "__main__":
    main()
