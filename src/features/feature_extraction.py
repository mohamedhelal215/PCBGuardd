# Shape & Texture feature extraction
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from src.features.edge_features import edge_features
from src.registration.align import align_template

CLASSES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}


def shape_features(mask):
    names = ["area", "perimeter", "aspect_ratio", "extent", "solidity", "circularity"]
    names += [f"hu{i}" for i in range(1, 8)] + [f"chain{i}" for i in range(8)]
    f = {"shape_" + n: 0.0 for n in names}

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return f
    c = max(contours, key=cv2.contourArea)  # biggest blob

    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))

    f["shape_area"] = area
    f["shape_perimeter"] = perimeter
    f["shape_aspect_ratio"] = w / h
    f["shape_extent"] = area / (w * h)
    f["shape_solidity"] = area / hull if hull else 0.0
    f["shape_circularity"] = 4 * np.pi * area / perimeter**2 if perimeter else 0.0

    # Hu moments (log scale)
    for i, v in enumerate(cv2.HuMoments(cv2.moments(c)).flatten(), 1):
        f[f"shape_hu{i}"] = float(-np.sign(v) * np.log10(abs(v) + 1e-30))

    # chain code: how often the boundary moves in each of 8 directions
    pts = c[:, 0, :]
    if len(pts) > 1:
        d = np.roll(pts, -1, axis=0) - pts
        codes = np.round(np.arctan2(-d[:, 1], d[:, 0]) / (np.pi / 4)).astype(int) % 8
        for i, v in enumerate(np.bincount(codes, minlength=8) / len(codes)):
            f[f"shape_chain{i}"] = float(v)
    return f


def texture_features(gray):
    f = {}

    # GLCM
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix((gray // 32).astype(np.uint8), [1], angles,
                        levels=8, symmetric=True, normed=True)
    for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        f[f"tex_glcm_{p}"] = float(graycoprops(glcm, p).mean())

    # LBP
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    for i, v in enumerate(np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size):
        f[f"tex_lbp{i}"] = float(v)

    # HOG
    h = hog(cv2.resize(gray, (64, 64)), orientations=9,
            pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    for i, v in enumerate(h):
        f[f"tex_hog{i}"] = float(v)
    return f


def extract_features(test, ref, mask, box, pad=8):
    x1, y1, x2, y2 = box
    roi = np.s_[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    t, r, m = test[roi], ref[roi], mask[roi]

    f = shape_features(m)
    f.update(texture_features(t))
    f.update(edge_features(t, r))

    # was copper added or removed?
    change = t.astype(float) - r.astype(float)
    f["ctx_intensity_change"] = float(change[m > 0].mean() / 255) if (m > 0).any() else 0.0
    f["ctx_ref_copper_ratio"] = float((r > 127).mean())
    f["ctx_test_copper_ratio"] = float((t > 127).mean())
    return f


def features_from_mask(test, ref, mask, min_area=5):
    """Takes the segmentation mask and returns one row per defect."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    rows = []
    for x, y, w, h, area in stats[1:n].tolist():
        if area >= min_area:
            box = (x, y, x + w, y + h)
            row = dict(zip(["x1", "y1", "x2", "y2"], box))
            row.update(extract_features(test, ref, mask, box))
            rows.append(row)
    return pd.DataFrame(rows)


def difference_mask(test, ref):
    diff = cv2.absdiff(cv2.medianBlur(test, 3), cv2.medianBlur(ref, 3))
    _, mask = cv2.threshold(diff, 127, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def build_table(data, list_file):
    """Training table from the DeepPCB annotations."""
    rows = []
    for line in (data / list_file).read_text().split("\n"):
        if not line.strip():
            continue
        img, ann = line.split()
        stem = str(data / img)[:-4]
        test = cv2.imread(stem + "_test.jpg", 0)
        ref = cv2.imread(stem + "_temp.jpg", 0)
        ref = align_template(ref, test)
        mask = difference_mask(test, ref)
        for a in (data / ann).read_text().split("\n"):
            if a.strip():
                x1, y1, x2, y2, label = map(int, a.replace(",", " ").split())
                row = {"image": img, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                       "label": CLASSES[label]}
                row.update(extract_features(test, ref, mask, (x1, y1, x2, y2)))
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in ["trainval", "test"]:
        df = build_table(Path(args.data), f"{name}.txt")
        df.to_csv(f"{args.out}/features_{name}.csv", index=False)
        print(name, df.shape)
