import json
import cv2
import numpy as np

from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils

from src.config_parser import load_config
from src.inference import GroundedSamInferencer


ROOT = Path("Data/ycb/ycbv")
MAX_IMAGES = 20

CATEGORIES = {
    1: "master chef can",
    2: "cracker box",
    3: "sugar box",
    4: "tomato soup can",
    5: "mustard bottle",
    6: "tuna fish can",
    7: "pudding box",
    8: "gelatin box",
    9: "potted meat can",
    10: "banana",
    11: "pitcher",
    12: "bleach cleanser bottle",
    13: "bowl",
    14: "mug",
    15: "power drill",
    16: "wood block",
    17: "scissors",
    18: "large marker",
    19: "large clamp",
    20: "extra large clamp",
    21: "foam brick"
}


def encode_mask(mask):

    rle = mask_utils.encode(
        np.asfortranarray(mask.astype(np.uint8))
    )

    rle["counts"] = rle["counts"].decode("ascii")

    return rle


def prepare_dataset():

    images = []
    annotations = []
    samples = []

    targets = json.loads(
        (ROOT / "test_targets_bop19.json").read_text()
    )

    pairs = sorted({
        (t["scene_id"], t["im_id"])
        for t in targets
    })[:MAX_IMAGES]

    ann_id = 1

    for image_id, (scene_id, im_id) in enumerate(pairs, 1):

        scene = ROOT / "test" / f"{scene_id:06d}"

        gt = json.loads(
            (scene / "scene_gt.json").read_text()
        )

        info = json.loads(
            (scene / "scene_gt_info.json").read_text()
        )

        path = scene / "rgb" / f"{im_id:06d}.png"

        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Missing image: {path}")

        h, w = frame.shape[:2]

        images.append({
            "id": image_id,
            "width": w,
            "height": h,
            "file_name": str(path)
        })

        samples.append((image_id, path))

        for i, obj in enumerate(gt[str(im_id)]):

            mask_path = (
                scene / "mask_visib" /
                f"{im_id:06d}_{i:06d}.png"
            )

            mask = cv2.imread(str(mask_path), 0)

            if mask is None:
                raise RuntimeError(
                    f"Missing mask: {mask_path}"
                )

            mask = mask > 0

            if not mask.any():
                continue

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": obj["obj_id"],
                "bbox": info[str(im_id)][i]["bbox_visib"],
                "segmentation": encode_mask(mask),
                "area": int(mask.sum()),
                "iscrowd": 0
            })

            ann_id += 1

    coco = COCO()

    coco.dataset = {
        "info": {},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": k, "name": v}
            for k, v in CATEGORIES.items()
        ]
    }

    coco.createIndex()

    return coco, samples


def main():

    config = load_config("configs/config_1.yaml")

    coco, samples = prepare_dataset()

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=list(CATEGORIES.values())
    )

    category_ids = {
        v: k for k, v in CATEGORIES.items()
    }

    box_results = []
    mask_results = []

    unmatched = {}
    total_detections = 0

    for index, (image_id, path) in enumerate(samples):

        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Missing image: {path}")

        detections, _, _ = inferencer.predict(frame)

        total_detections += len(detections)

        print(
            f"{index+1}/{len(samples)}: "
            f"{len(detections)} detections"
        )

        for det in detections:

            label = det.label.lower().strip()

            if label not in category_ids:
                unmatched[label] = unmatched.get(label, 0) + 1

            # Do not discard unmatched predictions.

            x1, y1, x2, y2 = det.bbox

            if x2 <= x1 or y2 <= y1:
                continue

            box_results.append({
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x1, y1, x2-x1, y2-y1],
                "score": det.confidence
            })

            if det.mask is not None:

                mask_results.append({
                    "image_id": image_id,
                    "category_id": 1,
                    "segmentation": encode_mask(det.mask),
                    "score": det.confidence
                })

    for results, mode in [
        (box_results, "bbox"),
        (mask_results, "segm")
    ]:

        print(f"\nClass-agnostic evaluation: {mode}")

        if not results:
            print("No predictions")
            continue

        predictions = coco.loadRes(results)

        evaluator = COCOeval(
            coco, predictions, mode
        )

        # Disable category matching.
        evaluator.params.useCats = 0

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    print("\nEvaluation summary")
    print("Images:", len(samples))
    print("Ground truth objects:", len(coco.anns))
    print("Total detections:", total_detections)
    print("Evaluated boxes:", len(box_results))
    print("Evaluated masks:", len(mask_results))
    print("Unmatched labels:", sum(unmatched.values()))
    print("Empty labels:", unmatched.get("", 0))
    print("Unmatched details:", unmatched)


if __name__ == "__main__":
    main()
