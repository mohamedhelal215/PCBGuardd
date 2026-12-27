import cv2

from src.preprocessing.enhancement import enhance


class PCBImagePreprocessor:

    def preprocess(self, sample, method="none"):

        template = sample["template"]
        test = sample["test"]

        # Check image dimensions
        if template.shape != test.shape:
            raise ValueError(
                f"Image dimensions do not match: "
                f"{template.shape} vs {test.shape}"
            )

        # Convert images to grayscale
        template_gray = cv2.cvtColor(
            template, cv2.COLOR_BGR2GRAY
        )

        test_gray = cv2.cvtColor(
            test, cv2.COLOR_BGR2GRAY
        )

        template_gray = enhance(template_gray, method)
        test_gray = enhance(test_gray, method)

        # Calculate absolute difference
        difference = cv2.absdiff(
            template_gray,
            test_gray
        )

        return {
            "image_id": sample["image_id"],
            "template_gray": template_gray,
            "test_gray": test_gray,
            "difference": difference,
            "annotations": sample.get("annotations", []),
            "split": sample.get("split")
        }