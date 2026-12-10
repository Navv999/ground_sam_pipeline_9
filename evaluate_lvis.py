
import cv2
import numpy as np

from pathlib import Path
from lvis import LVIS, LVISResults, LVISEval
from pycocotools import mask as mask_utils

from src.config_parser import load_config
from src.inference import GroundedSamInferencer


IMAGE_DIR = Path("Data/coco/val2017")
ANN_FILE = "Data/lvis/lvis_v1_val.json"

MAX_IMAGES = 20

CATEGORIES = [
    "person",
    "car",
    "dog",
    "cat",
    "chair",
    "bottle",
    "banana",
    "bicycle",
    "backpack",
    "umbrella"
]


def main():

    config = load_config("configs/config_1.yaml")

    lvis = LVIS(ANN_FILE)

    category_ids = {}

    for cat in lvis.load_cats(lvis.get_cat_ids()):

        names = [cat["name"]] + cat.get("synonyms", [])

        names = [
            name.replace("_", " ").lower()
            for name in names
        ]

        for prompt in CATEGORIES:

            if prompt in names:
                category_ids[prompt] = cat["id"]

    prompts = list(category_ids.keys())

    print("Selected categories:", category_ids)

    if not prompts:
        raise RuntimeError("No matching categories")

    # Select locally available images

    samples = []

    for img in lvis.load_imgs(
        sorted(lvis.get_img_ids())
    ):

        filename = img["coco_url"].split("/")[-1]

        path = IMAGE_DIR / filename

        if path.exists():

            samples.append((img["id"], path))

    print("Available images:", len(samples))

    samples = samples[:MAX_IMAGES]

    if not samples:
        raise RuntimeError("No matching local images")

    image_ids = [
        image_id for image_id, _ in samples
    ]

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=prompts
    )

    box_results = []
    mask_results = []
    unmatched = {}

    for index, (image_id, path) in enumerate(samples):

        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Missing image: {path}")

        detections, _, _ = inferencer.predict(frame)

        print(
            f"{index+1}/{len(samples)}: "
            f"{len(detections)} detections"
        )

        for det in detections:

            label = det.label.lower().strip()

            if label not in category_ids:

                unmatched[label] = (
                    unmatched.get(label, 0) + 1
                )

                continue

            x1, y1, x2, y2 = det.bbox

            if x2 <= x1 or y2 <= y1:
                continue

            box_results.append({
                "image_id": image_id,
                "category_id": category_ids[label],
                "bbox": [
                    x1, y1, x2-x1, y2-y1
                ],
                "score": det.confidence
            })

            if det.mask is not None:

                rle = mask_utils.encode(
                    np.asfortranarray(
                        det.mask.astype(np.uint8)
                    )
                )

                rle["counts"] = (
                    rle["counts"].decode("ascii")
                )

                mask_results.append({
                    "image_id": image_id,
                    "category_id": category_ids[label],
                    "segmentation": rle,
                    "score": det.confidence
                })

    # Native LVIS evaluation

    for results, mode in [
        (box_results, "bbox"),
        (mask_results, "segm")
    ]:

        print(f"\nEvaluating {mode}")

        if not results:
            print("No predictions")
            continue

        predictions = LVISResults(lvis, results)

        evaluator = LVISEval(
            lvis, predictions, mode
        )

        evaluator.params.img_ids = image_ids

        evaluator.params.cat_ids = sorted(
            set(category_ids.values())
        )

        evaluator.run()
        evaluator.print_results()

    print("\n--- Evaluation Summary ---")

    print("Images evaluated:", len(samples))
    print("Categories:", prompts)
    print("Evaluated boxes:", len(box_results))
    print("Evaluated masks:", len(mask_results))
    print("Unmatched labels:", unmatched)


if __name__ == "__main__":
    main()
