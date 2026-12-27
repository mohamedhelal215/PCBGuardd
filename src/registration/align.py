"""Align the template to the test image (ECC). Boxes stay in test-image coordinates."""
import cv2
import numpy as np


def align_template(template_gray, test_gray):
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            test_gray.astype(np.float32), template_gray.astype(np.float32), warp,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        return template_gray  # keep the original if ECC does not converge
    height, width = test_gray.shape
    return cv2.warpAffine(template_gray, warp, (width, height),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
