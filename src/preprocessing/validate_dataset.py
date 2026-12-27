from pathlib import Path
from collections import Counter

root = Path("Dataset/raw/PCBData")

stats = {
    "trainval": Counter(),
    "test": Counter()
}

classes = Counter()

for split in ["trainval", "test"]:

    split_file = root / f"{split}.txt"

    for line in split_file.read_text().splitlines():

        if not line.strip():
            continue

        image_rel, annotation_rel = line.split()

        base = root / Path(image_rel).with_suffix("")

        temp = Path(str(base) + "_temp.jpg")
        test = Path(str(base) + "_test.jpg")
        annotation = root / annotation_rel

        stats[split]["records"] += 1

        if not temp.exists():
            stats[split]["missing_temp"] += 1

        if not test.exists():
            stats[split]["missing_test"] += 1

        if not annotation.exists():
            stats[split]["missing_annotation"] += 1
            continue

        for row in annotation.read_text().splitlines():

            if not row.strip():
                continue

            values = row.split()

            if len(values) != 5:
                stats[split]["invalid"] += 1
                continue

            try:
                x1, y1, x2, y2, class_id = map(int, values)
            except ValueError:
                stats[split]["invalid"] += 1
                continue

            if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 640):
                stats[split]["invalid"] += 1

            if class_id not in range(1, 7):
                stats[split]["invalid"] += 1

            classes[class_id] += 1


print("\n========== DATASET VALIDATION ==========")

for split, result in stats.items():

    print(f"\n{split.upper()}")

    for key, value in result.items():
        print(f"{key}: {value}")


print("\n========== CLASS DISTRIBUTION ==========")

for class_id, count in sorted(classes.items()):
    print(f"Class {class_id}: {count} annotations")

print("\n========== END ==========")