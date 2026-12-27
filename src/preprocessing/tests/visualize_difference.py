import cv2

from dataset_loader import DeepPCBDataset
from image_preprocessor import PCBImagePreprocessor


# Load dataset
dataset = DeepPCBDataset()

records = dataset.load_split("trainval")

# Load first sample
sample = dataset.load_sample(records[0])

# Apply preprocessing
preprocessor = PCBImagePreprocessor()

processed = preprocessor.preprocess(sample)

# Convert Difference to BGR to draw colored annotations
difference = cv2.cvtColor(
    processed["difference"],
    cv2.COLOR_GRAY2BGR
)

# Draw annotations
for defect in processed["annotations"]:

    x1 = defect["x1"]
    y1 = defect["y1"]
    x2 = defect["x2"]
    y2 = defect["y2"]

    class_id = defect["class_id"]

    cv2.rectangle(
        difference,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    cv2.putText(
        difference,
        f"Class {class_id}",
        (x1, max(y1 - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1
    )

# Save result
output_path = "results/preprocessing/annotated_difference.png"

cv2.imwrite(output_path, difference)

print("Image ID:", sample["image_id"])
print("Annotations:", len(sample["annotations"]))
print("Output:", output_path)
print("Difference visualization completed!")