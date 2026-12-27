"""End-to-end inspection: preprocessing -> mask -> localization -> features -> classification."""
import cv2
import pandas as pd

from src.features.feature_extraction import difference_mask, extract_features
from src.preprocessing.image_preprocessor import PCBImagePreprocessor
from src.registration.align import align_template
from src.segmentation.segmentation import draw_defects, localize_defects


def inspect(template, test, model, image_id="uploaded", min_area=15, pad=10, method="none"):
    """template/test are BGR images of the same size. Returns defects with their class."""
    data = PCBImagePreprocessor().preprocess(
        {"image_id": image_id, "template": template, "test": test}, method)
    ref_gray, test_gray = data["template_gray"], data["test_gray"]

    # Same mask as the one used to build the training features.
    ref_gray = align_template(ref_gray, test_gray)
    mask = difference_mask(test_gray, ref_gray)
    defects = localize_defects(mask, min_area=min_area)

    # DeepPCB boxes (used for training) keep a margin around each defect.
    height, width = test_gray.shape
    for d in defects:
        d["x1"], d["y1"] = max(0, d["x1"] - pad), max(0, d["y1"] - pad)
        d["x2"], d["y2"] = min(width, d["x2"] + pad), min(height, d["y2"] + pad)
        for key in ("x", "y", "width", "height"):
            del d[key]

    if defects:
        rows = pd.DataFrame([
            extract_features(test_gray, ref_gray, mask,
                             (d["x1"], d["y1"], d["x2"], d["y2"]))
            for d in defects])
        X = rows[list(model.feature_names_in_)].fillna(0)
        proba = model.predict_proba(X)
        for d, p in zip(defects, proba):
            d["class"] = str(model.classes_[p.argmax()])
            d["confidence"] = float(p.max())

    output = draw_defects(test, defects)
    for d in defects:
        cv2.putText(output, d["class"], (d["x1"], d["y2"] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return {"difference": cv2.absdiff(ref_gray, test_gray), "mask": mask,
            "defects": defects, "output": output}
