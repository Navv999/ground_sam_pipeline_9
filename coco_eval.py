import cv2
import json
import time
import torch
import numpy as np

from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils

from src.config_parser import load_config
from src.inference import GroundedSamInferencer


IMAGE_DIR = "Data/coco/val2017"

ANN_FILE = (
    "Data/coco/val2017/annotations/instances_val2017.json"
)

CATEGORIES = ["person", "car", "dog"]

MAX_IMAGES = 500

OUTPUT_DIR = Path("outputs/coco_evaluation")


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

    unmatched = {}
    total_detections = 0
    total_inference_ms = 0
    total_processing_time = 0

    device = config.models.device

    use_cuda = (
        device.startswith("cuda")
        and torch.cuda.is_available()
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Process images

    for index, image_id in enumerate(image_ids):

        info = coco.loadImgs([image_id])[0]

        frame = cv2.imread(
            f"{IMAGE_DIR}/{info['file_name']}"
        )

        if frame is None:
            raise RuntimeError(
                f"Image not found: {info['file_name']}"
            )

        start = time.perf_counter()

        detections, grounding_ms, sam_ms = (
            inferencer.predict(frame)
        )

        total_processing_time += (
            time.perf_counter() - start
        )

        total_inference_ms += grounding_ms + sam_ms

        total_detections += len(detections)

        print(
            f"{index+1}/{len(image_ids)}: "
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

    # Runtime statistics

    avg_inference = (
        total_inference_ms / len(image_ids)
    )

    fps = (
        len(image_ids) / total_processing_time
    )

    gpu_memory = None
    gpu_name = "CPU"

    if use_cuda:

        gpu_memory = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

        gpu_name = torch.cuda.get_device_name(device)

    # COCO evaluation

    metrics = {}

    for results, mode in [
        (box_results, "bbox"),
        (mask_results, "segm")
    ]:

        print(f"\nEvaluating {mode}")

        if not results:

            print("No predictions")

            metrics[mode] = {
                "mAP": None,
                "AP50": None,
                "AP75": None
            }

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

        metrics[mode] = {
            "mAP": float(evaluator.stats[0]),
            "AP50": float(evaluator.stats[1]),
            "AP75": float(evaluator.stats[2])
        }

    # Final evaluation report

    report = {
        "dataset": "COCO 2017 Validation",

        "images_evaluated": len(image_ids),

        "categories": CATEGORIES,

        "models": {
            "detector": config.models.grounding_dino_model_id,
            "segmenter": config.models.sam_model_type
        },

        "thresholds": {
            "box": config.thresholds.box,
            "text": config.thresholds.text,
            "nms_iou": config.thresholds.nms_iou
        },

        "postprocessing": "mean_prompt_scoring",

        "detection": metrics["bbox"],

        "segmentation": metrics["segm"],

        "performance": {
            "average_inference_ms": round(
                avg_inference, 2
            ),
            "processing_fps": round(fps, 2),
            "peak_gpu_memory_mib": (
                round(gpu_memory, 2)
                if gpu_memory is not None
                else None
            ),
            "device": device,
            "hardware": gpu_name
        },

        "predictions": {
            "total": total_detections,
            "evaluated_boxes": len(box_results),
            "evaluated_masks": len(mask_results),
            "unmatched": sum(unmatched.values()),
            "unmatched_details": unmatched
        }
    }

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    report_path = OUTPUT_DIR / "evaluation_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    # Clean terminal summary

    print("\n" + "=" * 45)
    print("        COCO EVALUATION SUMMARY")
    print("=" * 45)

    print("Dataset    : COCO 2017 Validation")
    print("Images     :", len(image_ids))
    print("Categories :", ", ".join(CATEGORIES))

    print("\n--- Detection Performance ---")

    for key, value in metrics["bbox"].items():
        if value is not None and value >= 0:
            print(f"{key:10}: {value*100:.2f}%")
        else:
            print(f"{key:10}: N/A")

    print("\n--- Segmentation Performance ---")

    for key, value in metrics["segm"].items():
        if value is not None and value >= 0:
            print(f"{key:10}: {value*100:.2f}%")
        else:
            print(f"{key:10}: N/A")

    print("\n--- Runtime Performance ---")

    print(f"Average inference : {avg_inference:.2f} ms")
    print(f"Processing FPS    : {fps:.2f}")

    if gpu_memory is not None:
        print(f"Peak GPU memory   : {gpu_memory:.2f} MiB")
    else:
        print("Peak GPU memory   : N/A")

    print(f"Hardware          : {gpu_name}")

    print("\n--- Prediction Summary ---")

    print("Total predictions :", total_detections)
    print("Evaluated boxes   :", len(box_results))
    print("Evaluated masks   :", len(mask_results))
    print("Unmatched labels  :", sum(unmatched.values()))

    print("=" * 45)

    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
