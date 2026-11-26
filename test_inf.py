from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config_parser import load_config
from src.inference import GroundedSamInferencer
from src.visualization import annotate_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    frame = cv2.imread(str(config.input.path))
    if frame is None:
        raise ValueError("This test requires an image input.")

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=config.prompts,
    )

    detections, grounding_ms, sam_ms = inferencer.predict(frame)

    annotated = annotate_frame(frame, detections)

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "inference_module_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Detections: {len(detections)}")
    print(f"Grounding DINO time: {grounding_ms:.1f} ms")
    print(f"SAM time: {sam_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()