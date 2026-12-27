import cv2

from dataset_loader import DeepPCBDataset

dataset = DeepPCBDataset()

records = dataset.load_split("trainval")

sample = dataset.load_sample(records[0])

image = sample["test"].copy()

for defect in sample["annotations"]:

    x1 = defect["x1"]
    y1 = defect["y1"]
    x2 = defect["x2"]
    y2 = defect["y2"]

    class_id = defect["class_id"]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    cv2.putText(
        image,
        f"Class {class_id}",
        (x1, max(y1 - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1
    )

output_path = "results/preprocessing/annotated_test.png"

cv2.imwrite(output_path, image)

print("Image ID:", sample["image_id"])
print("Annotations drawn:", len(sample["annotations"]))
print("Saved to:", output_path)