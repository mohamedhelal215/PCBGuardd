from dataset_loader import DeepPCBDataset
from collections import Counter

dataset = DeepPCBDataset()

data = dataset.load_all()

stats = {
    "trainval": {
        "records": 0,
        "missing_template": 0,
        "missing_test": 0,
        "missing_annotation": 0,
        "total_defects": 0
    },
    "test": {
        "records": 0,
        "missing_template": 0,
        "missing_test": 0,
        "missing_annotation": 0,
        "total_defects": 0
    }
}

class_counts = Counter()

for split, records in data.items():

    for record in records:

        stats[split]["records"] += 1

        if not record["template_path"].is_file():
            stats[split]["missing_template"] += 1

        if not record["test_path"].is_file():
            stats[split]["missing_test"] += 1

        if not record["annotation_path"].is_file():
            stats[split]["missing_annotation"] += 1
            continue

        annotations = dataset.load_annotations(
            record["annotation_path"]
        )

        stats[split]["total_defects"] += len(annotations)

        for defect in annotations:
            class_counts[defect["class_id"]] += 1


print("\n========== FULL LOADER TEST ==========")

for split, result in stats.items():

    print(f"\n{split.upper()}")

    for key, value in result.items():
        print(f"{key}: {value}")


print("\n========== CLASS DISTRIBUTION ==========")

for class_id, count in sorted(class_counts.items()):
    print(f"Class {class_id}: {count}")

print("\n========== FINAL RESULT ==========")

total_records = sum(
    result["records"] for result in stats.values()
)

total_missing = sum(
    result["missing_template"]
    + result["missing_test"]
    + result["missing_annotation"]
    for result in stats.values()
)

if total_records == 1500 and total_missing == 0:
    print("SUCCESS: All dataset records loaded correctly.")
else:
    print("WARNING: Some dataset records need investigation.")