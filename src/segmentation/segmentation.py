
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _gray(image: np.ndarray, name: str) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError(f"{name} must be a non-empty numpy image")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"{name} must be grayscale, BGR, or BGRA")


def segment_defects(
    template: np.ndarray,
    test: np.ndarray,
    threshold: int = 30,
    difference: Optional[np.ndarray] = None,
) -> np.ndarray:
    template_gray = _gray(template, "template")
    test_gray = _gray(test, "test")
    if template_gray.shape != test_gray.shape:
        raise ValueError("Template and test images must have the same dimensions")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")

    if difference is None:
        difference_gray = cv2.absdiff(template_gray, test_gray)
    else:
        difference_gray = _gray(difference, "difference")
        if difference_gray.shape != template_gray.shape:
            raise ValueError("difference must have the same dimensions as the images")

    _, binary = cv2.threshold(
        difference_gray, threshold, 255, cv2.THRESH_BINARY
    )
    return binary


def clean_mask(binary: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    if binary is None or not isinstance(binary, np.ndarray) or binary.ndim != 2:
        raise ValueError("binary must be a 2D numpy image")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def localize_defects(binary: np.ndarray, min_area: float = 5) -> List[Dict[str, Any]]:
    if binary is None or not isinstance(binary, np.ndarray) or binary.ndim != 2:
        raise ValueError("binary must be a 2D numpy image")
    if min_area < 0:
        raise ValueError("min_area cannot be negative")

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    defects: List[Dict[str, Any]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        defects.append({
            "x": int(x), "y": int(y),
            "width": int(width), "height": int(height),
            "x1": int(x), "y1": int(y),
            "x2": int(x + width), "y2": int(y + height),
            "area": area,
        })
    defects.sort(key=lambda item: (item["y"], item["x"]))
    return defects


def draw_defects(image: np.ndarray, defects: List[Dict[str, Any]]) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy image")
    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    for index, defect in enumerate(defects, start=1):
        x1, y1 = int(defect["x1"]), int(defect["y1"])
        x2, y2 = int(defect["x2"]), int(defect["y2"])
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 2)
        cv2.putText(output, str(index), (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                    cv2.LINE_AA)
    return output


def extract_regions(image: np.ndarray, defects: List[Dict[str, Any]]) -> List[np.ndarray]:
    height, width = image.shape[:2]
    regions = []
    for defect in defects:
        x1 = max(0, int(defect["x1"]))
        y1 = max(0, int(defect["y1"]))
        x2 = min(width, int(defect["x2"]))
        y2 = min(height, int(defect["y2"]))
        regions.append(image[y1:y2, x1:x2].copy())
    return regions


def _annotation_box(annotation: Dict[str, Any]) -> Tuple[int, int, int, int]:
    if all(key in annotation for key in ("x1", "y1", "x2", "y2")):
        return tuple(int(annotation[key]) for key in ("x1", "y1", "x2", "y2"))
    x, y = int(annotation["x"]), int(annotation["y"])
    return x, y, x + int(annotation["width"]), y + int(annotation["height"])


def evaluate_localization(
    defects: List[Dict[str, Any]], annotations: List[Dict[str, Any]],
    image_shape: Tuple[int, ...], iou_threshold: float = 0.1,
) -> Dict[str, Any]:
    height, width = image_shape[:2]
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    candidates = []
    for pred_i, pred in enumerate(defects):
        px1, py1, px2, py2 = _annotation_box(pred)
        for ann_i, ann in enumerate(annotations):
            ax1, ay1, ax2, ay2 = _annotation_box(ann)
            ix1, iy1 = max(px1, ax1), max(py1, ay1)
            ix2, iy2 = min(px2, ax2), min(py2, ay2)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = max(0, px2 - px1) * max(0, py2 - py1) + max(0, ax2 - ax1) * max(0, ay2 - ay1) - intersection
            iou = intersection / union if union else 0.0
            if iou >= iou_threshold:
                candidates.append((iou, pred_i, ann_i))
    candidates.sort(reverse=True)
    used_predictions, used_annotations = set(), set()
    for _, pred_i, ann_i in candidates:
        if pred_i not in used_predictions and ann_i not in used_annotations:
            used_predictions.add(pred_i)
            used_annotations.add(ann_i)

    tp = len(used_predictions)
    fp = len(defects) - tp
    fn = len(annotations) - len(used_annotations)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou_threshold": iou_threshold, "true_positives": tp,
        "false_positives": fp, "false_negatives": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "image_width": int(width), "image_height": int(height),
    }


def segmentation_pipeline(
    template: Any,
    test: Optional[np.ndarray] = None,
    threshold: int = 30,
    min_area: float = 5,
    kernel_size: int = 3,
) -> Dict[str, Any]:
    sample = template if isinstance(template, dict) else None
    if sample is not None:
        template_image = sample.get("template_gray", sample.get("template"))
        test_image = sample.get("test_gray", sample.get("test"))
        difference = sample.get("difference")
        if template_image is None or test_image is None:
            raise ValueError("sample must contain template/test images or their grayscale versions")
    else:
        template_image = template
        test_image = test
        difference = None
        if test_image is None:
            raise ValueError("test image is required when a sample dictionary is not provided")

    template_gray = _gray(template_image, "template")
    test_gray = _gray(test_image, "test")
    if template_gray.shape != test_gray.shape:
        raise ValueError("Template and test images must have the same dimensions")
    difference_gray = (
        _gray(difference, "difference") if difference is not None
        else cv2.absdiff(template_gray, test_gray)
    )
    binary = segment_defects(
        template_gray, test_gray, threshold=threshold, difference=difference_gray
    )
    cleaned = clean_mask(binary, kernel_size=kernel_size)
    defects = localize_defects(cleaned, min_area=min_area)
    output = draw_defects(test_image, defects)
    result = {
        "image_id": sample.get("image_id") if sample else None,
        "split": sample.get("split") if sample else None,
        "difference": difference_gray,
        "binary": binary,
        "mask": cleaned,
        "defects": defects,
        "regions": extract_regions(test_image, defects),
        "output": output,
        "defect_count": len(defects),
        "annotations": sample.get("annotations", []) if sample else [],
    }
    if sample is not None and "annotations" in sample:
        result["evaluation"] = evaluate_localization(
            defects, sample["annotations"], test_gray.shape
        )
    return result
