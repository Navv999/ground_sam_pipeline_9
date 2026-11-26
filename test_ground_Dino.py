from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image_rgb)

    print("Loading Grounding DINO processor and model...")

    processor = AutoProcessor.from_pretrained(
        config.models.grounding_dino_model_id
    )

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        config.models.grounding_dino_model_id
    )

    model.to(config.models.device)
    model.eval()

    inputs = processor(
        images=image,
        text=[config.prompts],
        return_tensors="pt",
    ).to(config.models.device)

    if config.models.device.startswith("cuda"):
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    if config.models.device.startswith("cuda"):
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start) * 1000

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.thresholds.box,
        text_threshold=config.thresholds.text,
        target_sizes=[image.size[::-1]],
    )[0]

    annotated = image_bgr.copy()

    for box, score, label in zip(
        results["boxes"],
        results["scores"],
        results["labels"],
    ):
        x1, y1, x2, y2 = map(int, box.tolist())
        text = f"{label} {score:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        print(
            f"Detected: label={label}, "
            f"confidence={score:.3f}, "
            f"box={[x1, y1, x2, y2]}"
        )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "grounding_dino_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Detections found: {len(results['boxes'])}")
    print(f"Grounding DINO time: {elapsed_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()