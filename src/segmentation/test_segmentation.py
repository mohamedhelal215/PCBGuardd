from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.image_preprocessor import PCBImagePreprocessor
from src.segmentation.segmentation import segmentation_pipeline


def main() -> None:
    template = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(template, (50, 150), (550, 190), (255, 255, 255), -1)
    test = template.copy()
    cv2.rectangle(test, (280, 150), (310, 190), (0, 0, 0), -1)

    sample = {
        "image_id": "synthetic_open_circuit",
        "template": template,
        "test": test,
        "annotations": [{
            "x1": 280, "y1": 150, "x2": 311, "y2": 191,
            "class_id": 1,
        }],
        "split": "synthetic",
    }

    preprocessor = PCBImagePreprocessor()
    processed = preprocessor.preprocess(sample)
    result = segmentation_pipeline(processed)

    output_dir = Path("results/segmentation")
    output_dir.mkdir(parents=True, exist_ok=True)
    images = {
        "template.png": template,
        "test.png": test,
        "difference.png": result["difference"],
        "binary.png": result["binary"],
        "mask.png": result["mask"],
        "output.png": result["output"],
    }
    for filename, image in images.items():
        if not cv2.imwrite(str(output_dir / filename), image):
            raise OSError(f"Could not save {output_dir / filename}")
    for index, region in enumerate(result["regions"], start=1):
        cv2.imwrite(str(output_dir / f"region_{index}.png"), region)

    print(f"Image: {result['image_id']}")
    print(f"Candidate regions: {result['defect_count']}")
    print(f"Boxes: {result['defects']}")
    print(f"Synthetic localization metrics: {result['evaluation']}")
    print(f"Images saved to: {output_dir}")


if __name__ == "__main__":
    main()
