import cv2
import numpy as np

from dataset_loader import DeepPCBDataset
from image_preprocessor import PCBImagePreprocessor


# Load one sample
dataset = DeepPCBDataset()

records = dataset.load_split("trainval")
sample = dataset.load_sample(records[0])

# Calculate Difference
preprocessor = PCBImagePreprocessor()
processed = preprocessor.preprocess(sample)

difference = processed["difference"]

# Create annotation mask
mask = np.zeros(difference.shape, dtype=np.uint8)

for defect in sample["annotations"]:

    x1 = defect["x1"]
    y1 = defect["y1"]
    x2 = defect["x2"]
    y2 = defect["y2"]

    mask[y1:y2, x1:x2] = 1


# Separate inside and outside pixels
inside = difference[mask == 1]
outside = difference[mask == 0]


def evaluate_region(name, pixels):

    print(f"\n{name}")
    print("-" * 35)

    print("Pixel count:", len(pixels))
    print("Mean Difference:", round(float(np.mean(pixels)), 3))

    for threshold in [10, 20, 30]:

        percentage = np.mean(pixels > threshold) * 100

        print(
            f"Pixels > {threshold}: {percentage:.2f}%"
        )


print("\n========== DIFFERENCE EVALUATION ==========")

print("Image ID:", sample["image_id"])

evaluate_region("INSIDE DEFECT BOXES", inside)

evaluate_region("OUTSIDE DEFECT BOXES", outside)

print("\n========== COMPARISON ==========")

inside_mean = np.mean(inside)
outside_mean = np.mean(outside)

print("Inside Mean:", round(float(inside_mean), 3))
print("Outside Mean:", round(float(outside_mean), 3))

if inside_mean > outside_mean:
    print("Defect regions have higher average difference.")
else:
    print("Outside regions have equal or higher average difference.")

print("\nEVALUATION COMPLETED")