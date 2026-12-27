import cv2
import numpy as np
import pandas as pd
import random
import math

from pathlib import Path


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "Dataset" / "raw" / "PCBData"

RESULTS_PATH = PROJECT_ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

NUM_SAMPLES = 100

RANDOM_SEED = 42


# ==========================================
# 2. ECC CONFIGURATION
# ==========================================

criteria = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    5000,
    1e-7
)


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def calculate_mae(image1, image2, mask):

    difference = cv2.absdiff(image1, image2)

    valid_pixels = mask > 0

    if not np.any(valid_pixels):
        return float("nan")

    return float(np.mean(difference[valid_pixels]))


def get_rotation_angle(warp):

    return math.degrees(
        math.atan2(warp[1, 0], warp[0, 0])
    )


# ==========================================
# 4. REGISTRATION FUNCTION
# ==========================================

def evaluate_pair(template_path, test_path):

    template = cv2.imread(
        str(template_path),
        cv2.IMREAD_GRAYSCALE
    )

    test = cv2.imread(
        str(test_path),
        cv2.IMREAD_GRAYSCALE
    )

    if template is None or test is None:
        return {"status": "Image loading failed"}

    if template.shape != test.shape:
        return {"status": "Dimension mismatch"}

    height, width = template.shape

    # Convert to float32
    template_float = template.astype(np.float32) / 255.0
    test_float = test.astype(np.float32) / 255.0

    # Gaussian Blur
    template_blur = cv2.GaussianBlur(
        template_float, (5, 5), 0
    )

    test_blur = cv2.GaussianBlur(
        test_float, (5, 5), 0
    )

    # Initial transformation
    warp = np.eye(2, 3, dtype=np.float32)

    try:

        # Apply ECC
        correlation, warp = cv2.findTransformECC(
            template_blur,
            test_blur,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria
        )

        # Align test image
        aligned = cv2.warpAffine(
            test,
            warp,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )

        # Create valid pixel mask
        source_mask = np.ones(
            (height, width),
            dtype=np.uint8
        ) * 255

        valid_mask = cv2.warpAffine(
            source_mask,
            warp,
            (width, height),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # MAE on the same valid region
        mae_before = calculate_mae(
            template,
            test,
            valid_mask
        )

        mae_after = calculate_mae(
            template,
            aligned,
            valid_mask
        )

        # Improvement percentage
        if mae_before > 0:
            improvement = (
                (mae_before - mae_after) / mae_before
            ) * 100
        else:
            improvement = 0.0

        return {
            "status": "Success",
            "correlation": float(correlation),
            "tx": float(warp[0, 2]),
            "ty": float(warp[1, 2]),
            "angle": get_rotation_angle(warp),
            "mae_before": mae_before,
            "mae_after": mae_after,
            "improvement_percent": improvement
        }

    except cv2.error:

        return {"status": "ECC failed"}


# ==========================================
# 5. COLLECT IMAGE PAIRS
# ==========================================

def collect_pairs():

    pairs = []

    template_images = list(
        DATASET_PATH.rglob("*_temp.jpg")
    )

    for template_path in template_images:

        test_path = template_path.with_name(
            template_path.name.replace(
                "_temp.jpg",
                "_test.jpg"
            )
        )

        if test_path.exists():

            pairs.append(
                (template_path, test_path)
            )

    return pairs


# ==========================================
# 6. MAIN EVALUATION
# ==========================================

def main():

    print("=" * 65)
    print("PCBGuard - 100 Images Registration Evaluation")
    print("=" * 65)

    pairs = collect_pairs()

    print("Available image pairs:", len(pairs))

    if not pairs:
        print("No image pairs found!")
        return

    # Reproducible random sampling
    random.seed(RANDOM_SEED)

    selected_pairs = random.sample(
        pairs,
        min(NUM_SAMPLES, len(pairs))
    )

    results = []

    for index, (template_path, test_path) in enumerate(
        selected_pairs, start=1
    ):

        print(
            f"[{index}/{len(selected_pairs)}] "
            f"Testing {template_path.stem}"
        )

        result = evaluate_pair(
            template_path,
            test_path
        )

        result["image"] = template_path.stem
        result["group"] = template_path.parent.parent.name

        results.append(result)

    # Save CSV
    df = pd.DataFrame(results)

    output_file = RESULTS_PATH / "registration_evaluation.csv"

    df.to_csv(
        output_file,
        index=False
    )

    # ======================================
    # 7. SUMMARY
    # ======================================

    successful = df[df["status"] == "Success"]

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total samples:", len(df))
    print("Successful:", len(successful))
    print("Failed:", len(df) - len(successful))

    if not successful.empty:

        improved = (
            successful["improvement_percent"] > 0
        ).sum()

        worsened = (
            successful["improvement_percent"] < 0
        ).sum()

        unchanged = (
            successful["improvement_percent"] == 0
        ).sum()

        print("\nImproved:", improved)
        print("Worsened:", worsened)
        print("Unchanged:", unchanged)

        print(
            "\nAverage ECC:",
            successful["correlation"].mean()
        )

        print(
            "Average MAE before:",
            successful["mae_before"].mean()
        )

        print(
            "Average MAE after:",
            successful["mae_after"].mean()
        )

        print(
            "Average improvement:",
            successful["improvement_percent"].mean(),
            "%"
        )

    print("\nCSV saved to:")
    print(output_file)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()