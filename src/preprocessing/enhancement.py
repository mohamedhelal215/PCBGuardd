"""Optional denoising / contrast enhancement applied to both grayscale images."""
import cv2

METHODS = ["none", "gaussian", "clahe"]


def enhance(gray, method="none"):
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if method == "none":
        return gray
    raise ValueError(f"Unknown enhancement method: {method}")
