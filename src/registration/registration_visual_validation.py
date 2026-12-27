import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path


# =========================
# PATHS
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "Dataset" / "raw" / "PCBData"

OUTPUT_PATH = PROJECT_ROOT / "results" / "visual_validation"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# =========================
# SAMPLES
# =========================

SAMPLES = [
    ("13000016", "group13000", "Improved"),
    ("12100011", "group12100", "Improved"),
    ("12000017", "group12000", "Improved"),
    ("20085166", "group20085", "Worsened"),
    ("50600049", "group50600", "Worsened"),
    ("12300222", "group12300", "Worsened"),
]


# =========================
# ECC SETTINGS
# =========================

MOTION = cv2.MOTION_EUCLIDEAN

CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    1000,
    1e-7
)


# =========================
# HELPER FUNCTIONS
# =========================

def calculate_mae(image1, image2, mask):

    difference = cv2.absdiff(image1, image2)

    valid_pixels = difference[mask > 0]

    if valid_pixels.size == 0:
        return float("nan")

    return float(np.mean(valid_pixels))


def create_overlay(template, test):

    return cv2.addWeighted(
        template,
        0.5,
        test,
        0.5,
        0
    )


# =========================
# MAIN
# =========================

results = []

for image_id, group, previous_result in SAMPLES:

    print(f"\nProcessing {image_id}...")

    folder = DATASET_PATH / group / image_id[:5]

    template_path = folder / f"{image_id}_temp.jpg"
    test_path = folder / f"{image_id}_test.jpg"

    if not template_path.exists() or not test_path.exists():

        print("Images not found. Skipping.")

        continue

    template = cv2.imread(str(template_path))
    test = cv2.imread(str(test_path))

    if template is None or test is None:

        print("Could not read images. Skipping.")

        continue

    if template.shape != test.shape:

        print("Image dimensions do not match. Skipping.")

        continue

    # Convert to grayscale
    template_gray = cv2.cvtColor(
        template,
        cv2.COLOR_BGR2GRAY
    )

    test_gray = cv2.cvtColor(
        test,
        cv2.COLOR_BGR2GRAY
    )

    height, width = template_gray.shape

    # =========================
    # ECC REGISTRATION
    # =========================

    warp_matrix = np.eye(2, 3, dtype=np.float32)

    try:

        correlation, warp_matrix = cv2.findTransformECC(
            template_gray,
            test_gray,
            warp_matrix,
            MOTION,
            CRITERIA
        )

    except cv2.error as error:

        print(f"ECC failed: {error}")

        continue

    # =========================
    # WARP TEST IMAGE
    # =========================

    aligned = cv2.warpAffine(
        test,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    aligned_gray = cv2.cvtColor(
        aligned,
        cv2.COLOR_BGR2GRAY
    )

    # =========================
    # VALID PIXEL MASK
    # =========================

    original_mask = np.full(
        (height, width),
        255,
        dtype=np.uint8
    )

    valid_mask = cv2.warpAffine(
        original_mask,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # =========================
    # DIFFERENCE
    # =========================

    template_gray = template_gray.astype(np.uint8)
    test_gray = test_gray.astype(np.uint8)

    diff_before = cv2.absdiff(
        template_gray,
        test_gray
    )

    diff_after = cv2.absdiff(
        template_gray,
        aligned_gray
    )

    # Use the SAME valid region for fair comparison
    mae_before = calculate_mae(
        template_gray,
        test_gray,
        valid_mask
    )

    mae_after = calculate_mae(
        template_gray,
        aligned_gray,
        valid_mask
    )

    improvement = (
        (mae_before - mae_after) / mae_before * 100
        if mae_before > 0
        else 0
    )

    # =========================
    # OVERLAYS
    # =========================

    overlay_before = create_overlay(
        template,
        test
    )

    overlay_after = create_overlay(
        template,
        aligned
    )

    # =========================
    # VISUALIZATION
    # =========================

    images = [
        (template, "Template", None),
        (test, "Original Test", None),
        (aligned, "Aligned Test", None),
        (overlay_before, "Overlay Before", None),
        (overlay_after, "Overlay After", None),
        (diff_before, "Difference Before", "gray"),
        (diff_after, "Difference After", "gray"),
        (valid_mask, "Valid Pixel Mask", "gray"),
    ]

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(20, 10)
    )

    for ax, (image, title, cmap) in zip(
        axes.flat,
        images
    ):

        if len(image.shape) == 3:

            ax.imshow(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )
            )

        else:

            ax.imshow(
                image,
                cmap=cmap
            )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{image_id} | ECC: {correlation:.4f}\n"
        f"MAE Before: {mae_before:.3f} | "
        f"MAE After: {mae_after:.3f} | "
        f"Improvement: {improvement:.2f}%",
        fontsize=13
    )

    plt.tight_layout()

    output_file = OUTPUT_PATH / f"{image_id}.png"

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # =========================
    # SAVE RESULTS
    # =========================

    results.append({

        "Image_ID": image_id,

        "Previous_Result": previous_result,

        "ECC_Correlation": correlation,

        "MAE_Before": mae_before,

        "MAE_After": mae_after,

        "Improvement_Percent": improvement,

        "Valid_Pixels_Percent": (
            np.count_nonzero(valid_mask)
            / valid_mask.size * 100
        ),

        "Warp_Matrix": warp_matrix.tolist()

    })

    print(f"ECC: {correlation:.4f}")
    print(f"MAE Before: {mae_before:.3f}")
    print(f"MAE After: {mae_after:.3f}")
    print(f"Improvement: {improvement:.2f}%")

# =========================
# SAVE CSV
# =========================

df = pd.DataFrame(results)

csv_path = OUTPUT_PATH / "visual_validation_results.csv"

df.to_csv(
    csv_path,
    index=False
)

print("\n================================")
print("VISUAL VALIDATION COMPLETED")
print("================================")

print(f"Images saved in: {OUTPUT_PATH}")
print(f"CSV saved in: {csv_path}")

print("\nResults:")
print(df.to_string(index=False))