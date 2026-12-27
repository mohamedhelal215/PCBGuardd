# PCBGuard Segmentation & Defect Localization

## Role in the pipeline

Segmentation consumes the grayscale Template and Test images and the absolute
difference produced by `PCBImagePreprocessor`. It thresholds the difference,
cleans the binary mask, and returns candidate bounding boxes and image crops.
These candidates are not assigned one of the six defect classes here; shape
and texture analysis and the classifier own that step.

## Input contract

Pass the dictionary returned by `PCBImagePreprocessor.preprocess(sample)` to
`segmentation_pipeline`. It contains `image_id`, `split`, `template_gray`,
`test_gray`, `difference`, and `annotations`. The function also keeps backward
compatibility with `segmentation_pipeline(template, test)` for experiments.

## Output contract

The returned dictionary contains the input identity, `difference`, raw binary
mask (`binary`), cleaned mask (`mask`), candidate boxes (`defects`), test-image
crops (`regions`), annotated visualization (`output`), and `defect_count`.
Each candidate has `x1`, `y1`, `x2`, `y2`, `x`, `y`, `width`, `height`, and
contour `area`. Coordinates use the top-left origin and half-open xyxy bounds.
When input annotations are present, `evaluation` reports one-to-one box
matching precision, recall, and F1 at IoU 0.1. This is localization evaluation,
not six-class classification accuracy.

## Parameters

- `threshold=30`: grayscale difference must exceed this value to become white.
- `kernel_size=3`: odd-sized rectangular morphology kernel.
- `min_area=5`: discard contours smaller than this contour area.

These are baseline values. They should be tuned on trainval data and reported
on the held-out test split without tuning on that split.

## Limitations

Difference segmentation depends on image alignment and can produce candidates
from residual alignment changes, illumination changes, or multiple nearby
defects merged into one contour. The pipeline preserves source annotations and
does not apply global ECC registration. Localization results should be reviewed
across multiple boards before downstream feature extraction is finalized.
