from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--box",
        nargs=4,
        type=float,
        required=True,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Bounding box around the target object in pixel coordinates.",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    if not image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise ValueError("This SAM smoke test accepts an image, not a video.")

    print("Loading SAM model...")

    sam = sam_model_registry[config.models.sam_model_type](
        checkpoint=str(config.models.sam_checkpoint)
    )
    sam.to(device=config.models.device)

    predictor = SamPredictor(sam)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    torch.cuda.synchronize()
    start = time.perf_counter()

    predictor.set_image(image_rgb)

    masks, scores, _ = predictor.predict(
        box=np.array(args.box),
        multimask_output=False,
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    mask = masks[0]
    score = float(scores[0])

    annotated = image_bgr.copy()
    overlay = image_bgr.copy()
    overlay[mask] = (0, 255, 0)

    annotated = cv2.addWeighted(
        overlay,
        0.45,
        annotated,
        0.55,
        0,
    )

    x1, y1, x2, y2 = map(int, args.box)

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "sam_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Mask shape: {mask.shape}")
    print(f"Mask score: {score:.3f}")
    print(f"SAM time: {elapsed_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()