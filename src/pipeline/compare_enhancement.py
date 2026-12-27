"""Compare preprocessing options on 250 trainval images and save the table."""
import joblib
import pandas as pd

from src.pipeline.evaluate import evaluate
from src.preprocessing.enhancement import METHODS


def main():
    model = joblib.load("models/pcb_rf_model.joblib")
    rows = [{"method": m, **evaluate(model, "trainval", m, limit=250)} for m in METHODS]
    table = pd.DataFrame(rows)
    table.to_csv("results/enhancement_comparison.csv", index=False)
    # The model was trained on trainval, so compare localization; class scores are optimistic.
    print(table[["method", "loc_precision", "loc_recall", "seconds_per_image"]].to_string(index=False))


if __name__ == "__main__":
    main()
