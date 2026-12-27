# PCBGuard – Image Registration Documentation

## 1. Introduction

Image Registration is the process of aligning two images of the same object so that corresponding points appear in the same positions.

In PCBGuard, the two images are:

- Template Image: The reference PCB image.
- Test Image: The PCB image being inspected.

The purpose is to reduce alignment differences before comparing the images.

## 2. ECC Registration

The project tested Enhanced Correlation Coefficient (ECC) registration using OpenCV.

Main function:

`cv2.findTransformECC()`

The selected motion model was:

`cv2.MOTION_EUCLIDEAN`

This model estimates rotation and translation between images.

### Registration Workflow

1. Convert Template and Test images to grayscale.
2. Estimate the transformation using ECC.
3. Apply the estimated transformation using `cv2.warpAffine()`.
4. Compare the images before and after registration.
5. Evaluate the results.

## 3. Registration Evaluation

Registration was evaluated on a reproducible random sample of 100 images using random seed 42.

### Results

| Metric | Result |
|---|---:|
| Available Image Pairs | 1500 |
| Images Evaluated | 100 |
| Successful Evaluations | 100 |
| Failed Evaluations | 0 |
| Average ECC Correlation | 0.98299 |
| Average MAE Before | 5.4242 |
| Average MAE After | 4.7471 |
| Images Improved | 25 |
| Images Worsened | 75 |

### Average Improvement

The average per-image percentage improvement was approximately 2.92%.

The aggregate MAE also decreased from approximately 5.42 to 4.75.

Important:
The aggregate MAE change and the average per-image percentage improvement are different calculations.

## 4. Visual Validation

Six images were selected for visual inspection.

### Improved Samples

- 13000016
- 12100011
- 12000017

### Worsened Samples

- 20085166
- 50600049
- 12300222

The visual validation helped identify cases where registration improved or worsened the image comparison.

## 5. Important Observations

A high ECC correlation does not necessarily mean that registration improved defect inspection.

The Test image contains real PCB defects. The registration algorithm may attempt to align these differences as well.

Also, a lower Mean Absolute Error (MAE) does not independently prove that the registration preserved all defect information.

Therefore, ECC and MAE were treated as evaluation indicators, not as definitive proof of successful registration.

## 6. Final Registration Decision

Based on the evaluation:

1. ECC registration was not applied globally to all dataset images.
2. Original images were preserved.
3. Registration results were evaluated before being considered for use.
4. Registration should only be used when its benefit is validated.
5. The original image remains the fallback when registration is unsuccessful or unsuitable.

## 7. Related Project Files

Implementation:

- `src/registration/registration_test.py`
- `src/registration/registration_evaluation.py`
- `src/registration/registration_visual_validation.py`

Results:

- `results/registration/registration_evaluation.csv`
- `results/registration/visual_validation_results.csv`

Visual samples are also stored in:

`results/registration/`

## 8. Conclusion

ECC registration was implemented and evaluated on a sample of 100 images.

Although the average MAE decreased, only 25 images improved while 75 worsened according to the per-image MAE comparison.

Therefore, applying ECC to every image was not adopted as the default preprocessing strategy.

The project preserves the original images and uses registration only when its benefit is independently validated.