"""Sobel and Canny descriptors of the track boundaries around a candidate region."""
import cv2
import numpy as np


def edge_maps(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy), cv2.Canny(gray, 50, 150)


def edge_features(test_roi, ref_roi):
    f = {}
    stats = {}
    for name, image in (("test", test_roi), ("ref", ref_roi)):
        magnitude, canny = edge_maps(image)
        stats[name] = (float(magnitude.mean()) / 255, float((canny > 0).mean()),
                       cv2.connectedComponents(canny)[0] - 1)
    for i, key in enumerate(["sobel_mean", "canny_density", "canny_components"]):
        f[f"edge_{key}"] = stats["test"][i]
        f[f"edge_{key}_change"] = stats["test"][i] - stats["ref"][i]
    return f
