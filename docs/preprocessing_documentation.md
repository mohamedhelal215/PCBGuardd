# PCBGuard – Preprocessing Documentation

## 1. Dataset Overview

The project uses the DeepPCB dataset for PCB defect detection and classification.

The dataset contains:
- 1500 image records.
- 1000 Trainval records.
- 500 Test records.
- 6 defect classes.
- 10013 annotated defects.

### Defect Classes

| Class ID | Defect Name |
|---|---|
| 1 | Open Circuit |
| 2 | Short Circuit |
| 3 | Mouse Bite |
| 4 | Spur |
| 5 | Spurious Copper |
| 6 | Pin Hole |

## 2. Dataset Structure

Each dataset record contains three main files:

- Template Image: Reference PCB image.
- Test Image: PCB image containing possible defects.
- Annotation File: Contains defect bounding boxes and class IDs.

Each image has a resolution of 640 × 640 pixels.

### Annotation Format

Each annotation line contains:

`x1 y1 x2 y2 class_id`

Where:
- `x1, y1`: Top-left coordinates.
- `x2, y2`: Bottom-right coordinates.
- `class_id`: Defect class identifier.

## 3. Dataset Loader

Main file:

`src/preprocessing/dataset_loader.py`

The `DeepPCBDataset` class handles dataset loading.

Its main responsibilities are:

1. Reading Trainval and Test split files.
2. Building image and annotation paths.
3. Loading annotation coordinates and class IDs.
4. Loading Template and Test images.
5. Checking whether images can be read correctly.

The loader returns structured records containing the image ID, image paths, annotations, and split name.

## 4. Dataset Validation Results

The complete dataset loading test produced the following results:

| Metric | Trainval | Test |
|---|---:|---:|
| Records | 1000 | 500 |
| Missing Template Images | 0 | 0 |
| Missing Test Images | 0 | 0 |
| Missing Annotations | 0 | 0 |
| Annotated Defects | 6873 | 3140 |

Total annotated defects: 10013.

All official dataset records were loaded successfully.

\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
# PCBGuard – Preprocessing Documentation

# Part 1: Dataset & Data Loading

## 1. Dataset Overview

The project uses the DeepPCB dataset for PCB defect detection and classification.

The dataset contains:
- 1500 image records.
- 1000 Trainval records.
- 500 Test records.
- 6 defect classes.
- 10013 annotated defects.

### Defect Classes

| Class ID | Defect Name |
|---|---|
| 1 | Open Circuit |
| 2 | Short Circuit |
| 3 | Mouse Bite |
| 4 | Spur |
| 5 | Spurious Copper |
| 6 | Pin Hole |

## 2. Dataset Structure

Each dataset record contains three main files:

- Template Image: Reference PCB image.
- Test Image: PCB image containing possible defects.
- Annotation File: Contains defect bounding boxes and class IDs.

Each image has a resolution of 640 × 640 pixels.

### Annotation Format

Each annotation line contains:

`x1 y1 x2 y2 class_id`

Where:
- `x1, y1`: Top-left coordinates.
- `x2, y2`: Bottom-right coordinates.
- `class_id`: Defect class identifier.

## 3. Dataset Loader

Main file:

`src/preprocessing/dataset_loader.py`

The `DeepPCBDataset` class handles dataset loading.

Its main responsibilities are:

1. Reading Trainval and Test split files.
2. Building image and annotation paths.
3. Loading annotation coordinates and class IDs.
4. Loading Template and Test images.
5. Checking whether images can be read correctly.

The loader returns structured records containing the image ID, image paths, annotations, and split name.

## 4. Dataset Validation Results

The complete dataset loading test produced the following results:

| Metric | Trainval | Test |
|---|---:|---:|
| Records | 1000 | 500 |
| Missing Template Images | 0 | 0 |
| Missing Test Images | 0 | 0 |
| Missing Annotations | 0 | 0 |
| Annotated Defects | 6873 | 3140 |

Total annotated defects: 10013.

All official dataset records were loaded successfully.

---

# Part 2: Image Preprocessing

## 5. Preprocessing Overview

Main file:

`src/preprocessing/image_preprocessor.py`

The preprocessing stage prepares the Template and Test images for subsequent image analysis.

The implemented operations are:

1. Grayscale Conversion.
2. Absolute Difference Calculation.

The original images and annotations are preserved.

## 6. Grayscale Conversion

Both Template and Test images are converted from BGR color images into grayscale images.

OpenCV function:

`cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)`

### Why Grayscale?

- Reduces image complexity.
- Converts three color channels into one intensity channel.
- Simplifies subsequent image comparison.

### Input and Output

Input:
- Template: 640 × 640 × 3
- Test: 640 × 640 × 3

Output:
- Template Gray: 640 × 640
- Test Gray: 640 × 640

## 7. Absolute Difference

After grayscale conversion, the difference between the two images is calculated.

OpenCV function:

`cv2.absdiff(template_gray, test_gray)`

Mathematical representation:

`Difference(x,y) = |Template(x,y) - Test(x,y)|`

### How It Works

For every pixel:

1. Read the grayscale intensity of the Template image.
2. Read the grayscale intensity of the Test image.
3. Calculate the absolute difference.
4. Store the result in the Difference image.

### Why Absolute Difference?

The Template image acts as a reference, while the Test image contains the PCB being inspected.

Comparing both images helps highlight regions that differ between the reference and test images.

Important:
Not every difference represents a defect. Differences may also result from alignment variations, image edges, or other visual changes.

## 8. Preprocessing Test Results

The first preprocessing test used image:

`20085000`

Results:

| Operation | Output Shape |
|---|---|
| Template Gray | 640 × 640 |
| Test Gray | 640 × 640 |
| Difference | 640 × 640 |

The image loading and preprocessing operations completed successfully.

The generated images were visually inspected.

## 9. Difference Evaluation

The purpose of this evaluation is to compare the average pixel difference:

- Inside annotated defect bounding boxes.
- Outside annotated defect bounding boxes.

### Evaluation on One Sample

Image ID: `20085000`

| Metric | Inside Bounding Boxes | Outside Bounding Boxes |
|---|---:|---:|
| Mean Difference | 41.331 | 1.071 |
| Pixels > 10 | 27.57% | 0.85% |
| Pixels > 20 | 21.29% | 0.54% |
| Pixels > 30 | 17.98% | 0.43% |

The average difference inside the annotated regions was higher than outside those regions.

## 10. Batch Evaluation

The evaluation was extended to all 1500 official dataset records.

### Trainval Results

| Metric | Result |
|---|---:|
| Images Evaluated | 1000 |
| Average Inside Difference | 33.136 |
| Average Outside Difference | 4.059 |
| Images with Inside > Outside | 1000 |
| Percentage | 100.0% |

### Test Results

| Metric | Result |
|---|---:|
| Images Evaluated | 500 |
| Average Inside Difference | 30.247 |
| Average Outside Difference | 5.536 |
| Images with Inside > Outside | 499 |
| Percentage | 99.8% |

### Important Observation

One Test image, `12300223`, had a higher average difference outside the annotated bounding boxes than inside them.

This image was retained in the evaluation. No records were excluded.

### Interpretation

The results show that annotated defect regions generally have higher average pixel differences than regions outside the annotations.

However, these percentages do NOT represent defect detection accuracy or segmentation accuracy.

They describe only the comparison between average pixel differences inside and outside annotated bounding boxes.

## 11. Final Preprocessing Decisions

The following decisions were adopted:

1. Keep the original Template and Test images unchanged.
2. Use grayscale conversion as the baseline preprocessing operation.
3. Use `cv2.absdiff()` to generate the Difference image.
4. Preserve the original annotations.
5. Do not apply a global ECC registration correction to all images.
6. Do not apply thresholding or morphological operations at this stage.
7. Keep all 1500 records, including the exceptional image.

## 12. Output of the Preprocessing Stage

The preprocessing module provides:

- `template_gray`
- `test_gray`
- `difference`
- `annotations`
- `image_id`
- `split`

These outputs can be passed to the next project stage:

**Segmentation & Defect Localization**

The segmentation module can use the Difference image and the original annotations as inputs for further analysis.