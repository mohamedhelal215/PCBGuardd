from dataset_loader import DeepPCBDataset


dataset = DeepPCBDataset()

# Load dataset splits
data = dataset.load_all()

trainval = data["trainval"]
test = data["test"]

print("========== DATASET LOADER TEST ==========")

print("Trainval records:", len(trainval))
print("Test records:", len(test))

# Inspect first record
sample = trainval[0]

print("\n========== FIRST RECORD ==========")

for key, value in sample.items():
    print(f"{key}: {value}")

# Check image and annotation paths
print("\n========== FILE CHECK ==========")

print("Template exists:", sample["template_path"].exists())
print("Test exists:", sample["test_path"].exists())
print("Annotation exists:", sample["annotation_path"].exists())

# Load annotations
annotations = dataset.load_annotations(
    sample["annotation_path"]
)

print("\n========== ANNOTATIONS ==========")

print("Number of defects:", len(annotations))

for defect in annotations:
    print(defect)

print("\n========== TEST COMPLETED ==========")
# Test actual image loading

sample_data = dataset.load_sample(sample)

print("\n========== IMAGE LOADING TEST ==========")

print("Image ID:", sample_data["image_id"])

print("Template Shape:", sample_data["template"].shape)

print("Test Shape:", sample_data["test"].shape)

print("Annotations:", len(sample_data["annotations"]))

print("Split:", sample_data["split"])

print("\nIMAGE LOADING SUCCESSFUL")