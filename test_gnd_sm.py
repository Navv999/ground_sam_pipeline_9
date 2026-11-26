from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import load_config
from src.schemas import Detection


def synchronize(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    device = config.models.device

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    print("Loading Grounding DINO...")
    processor = AutoProcessor.from_pretrained(
        config.models.grounding_dino_model_id
    )

    grounding_dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        config.models.grounding_dino_model_id
    ).to(device)

    grounding_dino.eval()

    print("Loading SAM...")
    sam = sam_model_registry[config.models.sam_model_type](
        checkpoint=str(config.models.sam_checkpoint)
    )
    sam.to(device=device)

    sam_predictor = SamPredictor(sam)

    inputs = processor(
        images=pil_image,
        text=[config.prompts],
        return_tensors="pt",
    ).to(device)

    synchronize(device)
    grounding_start = time.perf_counter()

    with torch.inference_mode():
        outputs = grounding_dino(**inputs)

    synchronize(device)
    grounding_time_ms = (time.perf_counter() - grounding_start) * 1000

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.thresholds.box,
        text_threshold=config.thresholds.text,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    boxes = results["boxes"]
    scores = results["scores"]
    labels = results["text_labels"]

    print(f"Grounding DINO detections: {len(boxes)}")

    if len(boxes) == 0:
        print("No objects passed the configured thresholds.")
        return

    synchronize(device)
    segmentation_start = time.perf_counter()

    sam_predictor.set_image(image_rgb)

    input_boxes = boxes.to(device=device, dtype=torch.float32)

    transformed_boxes = sam_predictor.transform.apply_boxes_torch(
        input_boxes,
        image_rgb.shape[:2],
    )

    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    synchronize(device)
    segmentation_time_ms = (time.perf_counter() - segmentation_start) * 1000

    detections: list[Detection] = []

    for instance_id, (box, score, label, mask) in enumerate(
        zip(boxes, scores, labels, masks)
    ):
        detections.append(
            Detection(
                instance_id=instance_id,
                label=label,
                confidence=float(score),
                bbox=[float(value) for value in box.tolist()],
                mask=mask[0].detach().cpu().numpy().astype(bool),
            )
        )

    annotated = image_bgr.copy()

    for detection in detections:
        overlay = annotated.copy()
        overlay[detection.mask] = (0, 255, 0)

        annotated = cv2.addWeighted(
            overlay,
            0.45,
            annotated,
            0.55,
            0,
        )

        x1, y1, x2, y2 = map(int, detection.bbox)

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        text = f"{detection.label} {detection.confidence:.2f}"

        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        print(
            f"Instance {detection.instance_id}: "
            f"{detection.label}, "
            f"confidence={detection.confidence:.3f}, "
            f"box={detection.bbox}"
        )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "grounded_sam_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Grounding DINO time: {grounding_time_ms:.1f} ms")
    print(f"SAM time: {segmentation_time_ms:.1f} ms")
    print(f"Total instances: {len(detections)}")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()