"""End-to-end evaluation (localization + classification)."""
import argparse
import random
import time

import joblib

from src.features.feature_extraction import CLASSES
from src.pipeline.main_pipeline import inspect
from src.preprocessing.dataset_loader import DeepPCBDataset
from src.preprocessing.enhancement import METHODS
from src.segmentation.segmentation import evaluate_localization


def evaluate(model, split="test", method="none", limit=None):
    dataset = DeepPCBDataset()
    records = dataset.load_split(split)
    if limit:
        records = random.Random(0).sample(records, limit)
    tp = fp = fn = correct = 0
    seconds = 0.0
    for record in records:
        s = dataset.load_sample(record)
        start = time.time()
        defects = inspect(s["template"], s["test"], model, method=method)["defects"]
        seconds += time.time() - start
        r = evaluate_localization(defects, s["annotations"], s["test"].shape, iou_threshold=0.5)
        tp, fp, fn = tp + r["true_positives"], fp + r["false_positives"], fn + r["false_negatives"]
        # A defect counts as correct only if both its box (IoU >= 0.5) and class match.
        for label, name in CLASSES.items():
            pred = [d for d in defects if d["class"] == name]
            truth = [a for a in s["annotations"] if a["class_id"] == label]
            correct += evaluate_localization(pred, truth, s["test"].shape, 0.5)["true_positives"]
    n_pred, n_true = max(tp + fp, 1), tp + fn
    return {"loc_precision": tp / n_pred, "loc_recall": tp / n_true,
            "full_precision": correct / n_pred, "full_recall": correct / n_true,
            "seconds_per_image": seconds / len(records)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/pcb_rf_model.joblib")
    ap.add_argument("--split", default="test", choices=["test", "trainval"])
    ap.add_argument("--enhance", default="none", choices=METHODS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    result = evaluate(joblib.load(args.model), args.split, args.enhance, args.limit)
    print({k: round(v, 3) for k, v in result.items()})


if __name__ == "__main__":
    main()
