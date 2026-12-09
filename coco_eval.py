import cv2
import numpy as np

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils

from src.config_parser import load_config
from src.inference import GroundedSamInferencer


IMAGE_DIR = "Data/coco/val2017"
ANN_FILE = "Data/coco/val2017/annotations/instances_val2017.json"

CATEGORIES = ["person", "car", "dog"]
MAX_IMAGES = 20


def main():

    config = load_config("configs/config_1.yaml")
    coco = COCO(ANN_FILE)

    category_ids = {
        cat["name"]: cat["id"]
        for cat in coco.loadCats(coco.getCatIds())
        if cat["name"] in CATEGORIES
    }

    image_ids = sorted(coco.getImgIds())[:MAX_IMAGES]

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=CATEGORIES
    )

    box_results = []
    mask_results = []

    # Run inference on COCO images
    for index, image_id in enumerate(image_ids):

        info = coco.loadImgs([image_id])[0]

        frame = cv2.imread(
            f"{IMAGE_DIR}/{info['file_name']}"
        )

        if frame is None:
            raise RuntimeError(
                f"Image not found: {info['file_name']}"
            )

        detections, _, _ = inferencer.predict(frame)

        print(
            f"{index+1}/{len(image_ids)}: "
            f"{len(detections)} detections"
        )

        for det in detections:

            label = det.label.lower().strip()

            if label not in category_ids:
                continue

            x1, y1, x2, y2 = det.bbox

            if x2 <= x1 or y2 <= y1:
                continue

            # Convert bounding box to COCO format
            box_results.append({
                "image_id": image_id,
                "category_id": category_ids[label],
                "bbox": [x1, y1, x2-x1, y2-y1],
                "score": det.confidence
            })

            # Convert binary mask to RLE format
            if det.mask is not None:

                rle = mask_utils.encode(
                    np.asfortranarray(
                        det.mask.astype(np.uint8)
                    )
                )

                rle["counts"] = rle["counts"].decode("ascii")

                mask_results.append({
                    "image_id": image_id,
                    "category_id": category_ids[label],
                    "segmentation": rle,
                    "score": det.confidence
                })

    # Evaluate bounding boxes and segmentation masks
    for results, mode in [
        (box_results, "bbox"),
        (mask_results, "segm")
    ]:

        print(f"\nEvaluating {mode}")

        if not results:
            print("No predictions")
            continue

        predictions = coco.loadRes(results)

        evaluator = COCOeval(
            coco, predictions, mode
        )

        evaluator.params.imgIds = image_ids
        evaluator.params.catIds = list(
            category_ids.values()
        )

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()


if __name__ == "__main__":
    main()
