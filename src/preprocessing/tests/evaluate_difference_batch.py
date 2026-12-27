import cv2
import numpy as np
from dataset_loader import DeepPCBDataset
dataset = DeepPCBDataset()
data = dataset.load_all()
results = {
    "trainval": [],
    "test": []
}
failed_images = []

for split, records in data.items():

    print(f"\nEvaluating {split}...")

    for index, record in enumerate(records):

        sample = dataset.load_sample(record)

        template_gray = cv2.cvtColor(
            sample["template"],
            cv2.COLOR_BGR2GRAY
        )

        test_gray = cv2.cvtColor(
            sample["test"],
            cv2.COLOR_BGR2GRAY
        )

        difference = cv2.absdiff(
            template_gray,
            test_gray
        )

        mask = np.zeros(difference.shape, dtype=np.uint8)

        for defect in sample["annotations"]:

            x1 = defect["x1"]
            y1 = defect["y1"]
            x2 = defect["x2"]
            y2 = defect["y2"]

            mask[y1:y2, x1:x2] = 1

        inside = difference[mask == 1]
        outside = difference[mask == 0]

        if len(inside) == 0 or len(outside) == 0:
            continue

        results[split].append({
            "image_id": record["image_id"],
            "inside_mean": float(np.mean(inside)),
            "outside_mean": float(np.mean(outside)),
            "inside_gt_outside": (
                float(np.mean(inside)) >
                float(np.mean(outside))
            )
        })
        if np.mean(inside) <= np.mean(outside):
            failed_images.append({
                "split": split,
                "image_id": record["image_id"],
                "inside_mean": float(np.mean(inside)),
                "outside_mean": float(np.mean(outside))
            })

    print(f"Completed: {len(results[split])} images")

print("\n========== BATCH EVALUATION ==========")

for split, records in results.items():

    inside_means = [
        r["inside_mean"] for r in records
    ]

    outside_means = [
        r["outside_mean"] for r in records
    ]

    better = sum(
        r["inside_gt_outside"] for r in records
    )

    print(f"\n{split.upper()}")

    print("Images evaluated:", len(records))

    print(
        "Average inside difference:",
        round(np.mean(inside_means), 3)
    )

    print(
        "Average outside difference:",
        round(np.mean(outside_means), 3)
    )

    print(
        "Images with inside > outside:",
        f"{better}/{len(records)}"
    )

    print(
        "Percentage:",
        round(better / len(records) * 100, 2),
        "%"
    )
    print("\n========== FAILED IMAGES ==========")

    for item in failed_images:
        print(item)
    print("Total failed:", len(failed_images))

print("\n========== EVALUATION COMPLETED ==========")