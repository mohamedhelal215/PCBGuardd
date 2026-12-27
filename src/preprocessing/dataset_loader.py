from pathlib import Path


class DeepPCBDataset:

    def __init__(self, dataset_root="Dataset/raw/PCBData"):

        self.root = Path(dataset_root)

        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

    def load_split(self, split):

        if split not in ["trainval", "test"]:
            raise ValueError(
                "Split must be 'trainval' or 'test'"
            )

        split_file = self.root / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}"
            )

        records = []

        with open(split_file, "r") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 2:
                    raise ValueError(
                        f"Invalid line {line_number} in {split_file}"
                    )

                image_rel, annotation_rel = parts

                image_base = (
                    self.root / Path(image_rel).with_suffix("")
                )

                template_path = Path(
                    str(image_base) + "_temp.jpg"
                )

                test_path = Path(
                    str(image_base) + "_test.jpg"
                )

                annotation_path = self.root / annotation_rel

                image_id = Path(image_rel).stem

                record = {
                    "image_id": image_id,
                    "template_path": template_path,
                    "test_path": test_path,
                    "annotation_path": annotation_path,
                    "split": split
                }

                records.append(record)

        return records

    def load_annotations(self, annotation_path):

        annotation_path = Path(annotation_path)

        if not annotation_path.exists():
            raise FileNotFoundError(
                f"Annotation not found: {annotation_path}"
            )

        annotations = []

        with open(annotation_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    raise ValueError(
                        f"Invalid annotation at line {line_number}"
                    )

                x1, y1, x2, y2, class_id = map(int, values)

                annotations.append({
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "class_id": class_id
                })

        return annotations
    def load_sample(self, record):

        import cv2

        template = cv2.imread(
            str(record["template_path"])
        )

        test = cv2.imread(
            str(record["test_path"])
        )

        if template is None:
            raise ValueError(
                f"Cannot load template: {record['template_path']}"
            )

        if test is None:
            raise ValueError(
                f"Cannot load test image: {record['test_path']}"
            )

        annotations = self.load_annotations(
            record["annotation_path"]
        )

        return {
            "image_id": record["image_id"],
            "template": template,
            "test": test,
            "annotations": annotations,
            "split": record["split"]
        }
    def load_all(self):

        trainval_records = self.load_split("trainval")
        test_records = self.load_split("test")

        return {
            "trainval": trainval_records,
            "test": test_records
        }