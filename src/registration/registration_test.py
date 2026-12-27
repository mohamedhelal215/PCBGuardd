import cv2
import numpy as np
import matplotlib.pyplot as plt

# Image paths
template_path = "Dataset/raw/PCBData/group00041/00041/00041000_temp.jpg"
test_path = "Dataset/raw/PCBData/group00041/00041/00041000_test.jpg"

# Read images
template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
test = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)

if template is None or test is None:
    raise FileNotFoundError("Could not load images!")

# Convert images to float32
template_float = template.astype(np.float32) / 255.0
test_float = test.astype(np.float32) / 255.0

# Apply Gaussian Blur
template_blur = cv2.GaussianBlur(template_float, (5, 5), 0)
test_blur = cv2.GaussianBlur(test_float, (5, 5), 0)

# Initialize warp matrix
warp_matrix = np.eye(2, 3, dtype=np.float32)

# ECC criteria
criteria = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    5000,
    1e-7
)

# Apply ECC Registration
try:
    correlation, warp_matrix = cv2.findTransformECC(
        template_blur,
        test_blur,
        warp_matrix,
        cv2.MOTION_EUCLIDEAN,
        criteria
    )

    print("ECC Registration Successful!")
    print("Correlation:", correlation)
    print("Warp Matrix:")
    print(warp_matrix)

    # Align test image with template
    height, width = template.shape

    aligned_test = cv2.warpAffine(
        test,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

    # Difference before and after
    difference_before = cv2.absdiff(template, test)
    difference_after = cv2.absdiff(template, aligned_test)

    # Display results
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(template, cmap="gray")
    plt.title("Template")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(test, cmap="gray")
    plt.title("Original Test")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(aligned_test, cmap="gray")
    plt.title("Aligned Test")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(difference_after, cmap="hot")
    plt.title("Difference After Registration")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Difference before:", np.mean(difference_before))
    print("Difference after:", np.mean(difference_after))

except cv2.error as error:
    print("ECC Registration Failed!")
    print(error)