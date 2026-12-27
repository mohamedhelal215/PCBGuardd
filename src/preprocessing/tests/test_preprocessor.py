import cv2

from dataset_loader import DeepPCBDataset
from image_preprocessor import PCBImagePreprocessor


# Load dataset
dataset = DeepPCBDataset()

records = dataset.load_split("trainval")

# Load one sample
sample = dataset.load_sample(records[0])

# Preprocess sample
preprocessor = PCBImagePreprocessor()

processed = preprocessor.preprocess(sample)

print("========== PREPROCESSING TEST ==========")

print("Image ID:", processed["image_id"])

print(
    "Template Gray:",
    processed["template_gray"].shape
)

print(
    "Test Gray:",
    processed["test_gray"].shape
)

print(
    "Difference:",
    processed["difference"].shape
)

print(
    "Annotations:",
    len(processed["annotations"])
)

# Save results
output_dir = "results/preprocessing"

import os
os.makedirs(output_dir, exist_ok=True)

cv2.imwrite(
    f"{output_dir}/template_gray.png",
    processed["template_gray"]
)

cv2.imwrite(
    f"{output_dir}/test_gray.png",
    processed["test_gray"]
)

cv2.imwrite(
    f"{output_dir}/difference.png",
    processed["difference"]
)

print("\nImages saved successfully.")

print("\nPREPROCESSING TEST COMPLETED")