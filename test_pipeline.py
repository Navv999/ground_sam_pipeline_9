# from __future__ import annotations

# import argparse
# from pathlib import Path

# import cv2

# from src.config_parser import load_config
# from src.inference import GroundedSamInferencer
# from src.input_source import InputSource
# from src.metrics import MetricsTracker
# from src.pipeline import VisionPipeline


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config", required=True)
#     args = parser.parse_args()

#     config = load_config(args.config)

#     source = InputSource(config.input.path)

#     inferencer = GroundedSamInferencer(
#         model_config=config.models,
#         thresholds=config.thresholds,
#         prompts=config.prompts,
#     )

#     metrics = MetricsTracker(config.models.device)
#     metrics.start()

#     pipeline = VisionPipeline(
#         inferencer=inferencer,
#         metrics=metrics,
#         create_annotations=config.output.save_annotated_media,
#     )

#     try:
#         for frame_id, frame in source:
#             result, annotated_frame = pipeline.process_frame(
#                 frame_id,
#                 frame,
#             )

#             print(
#                 f"Frame {result.frame_id}: "
#                 f"{len(result.detections)} detection(s), "
#                 f"total={result.total_time_ms:.1f} ms"
#             )

#             if annotated_frame is not None:
#                 output_dir = Path(config.input.output_dir)
#                 output_dir.mkdir(parents=True, exist_ok=True)

#                 output_path = output_dir / "pipeline_smoke_test.png"
#                 cv2.imwrite(str(output_path), annotated_frame)

#                 print(f"Saved result: {output_path}")

#             break

#         print("Performance summary:")
#         print(pipeline.performance_summary())

#     finally:
#         source.release()


# if __name__ == "__main__":
#     main()/






from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config_parser import load_config
from src.inference import GroundedSamInferencer
from src.input_source import InputSource
from src.metrics import MetricsTracker
from src.pipeline import VisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=3,
        help="Maximum frames to process.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames while processing.",
    )

    parser.add_argument(
        "--save-preview",
        action="store_true",
        help="Save annotated test frames as PNG files.",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    source = InputSource(config.input.path)

    input_type = "image" if source.is_image else "video"

    print(f"Input type: {input_type}")
    print(f"Frame size: {source.frame_size}")
    print(f"Source FPS: {source.fps:.2f}")

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=config.prompts,
    )

    metrics = MetricsTracker(config.models.device)
    metrics.start()

    pipeline = VisionPipeline(
        inferencer=inferencer,
        metrics=metrics,
        create_annotations=True,
    )

    processed_frames = 0

    try:
        for frame_id, frame in source:
            result, annotated_frame = pipeline.process_frame(
                frame_id,
                frame,
            )

            print(
                f"Frame {result.frame_id}: "
                f"{len(result.detections)} detection(s), "
                f"grounding={result.grounding_time_ms:.1f} ms, "
                f"sam={result.segmentation_time_ms:.1f} ms, "
                f"total={result.total_time_ms:.1f} ms"
            )

            if annotated_frame is not None and args.save_preview:
                preview_dir = (
                    Path(config.input.output_dir) / "preview_frames"
                )
                preview_dir.mkdir(parents=True, exist_ok=True)

                preview_path = (
                    preview_dir / f"frame_{frame_id:06d}.png"
                )

                cv2.imwrite(str(preview_path), annotated_frame)
                print(f"Saved preview: {preview_path}")

            if annotated_frame is not None and args.show:
                cv2.imshow("Grounded SAM Preview", annotated_frame)

                delay = 0 if source.is_image else 1
                key = cv2.waitKey(delay) & 0xFF

                if key == ord("q"):
                    print("Preview stopped by user.")
                    break

            processed_frames += 1

            if processed_frames >= args.max_frames:
                break

        print("-" * 50)
        print(f"Processed frames: {processed_frames}")
        print("Performance summary:")
        print(pipeline.performance_summary())

    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()