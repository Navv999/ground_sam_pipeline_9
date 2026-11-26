from __future__ import annotations

import argparse

from src.config_parser import load_config
from src.exporter import OutputExporter
from src.inference import GroundedSamInferencer
from src.input_source import InputSource
from src.metrics import MetricsTracker
from src.pipeline import VisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configurable Grounding DINO + SAM vision pipeline."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of video frames to process.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    source = InputSource(config.input.path)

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
        create_annotations=config.output.save_annotated_media,
    )

    exporter = OutputExporter(
        output_dir=config.input.output_dir,
        json_filename=config.output.json_filename,
        save_masks=config.output.save_masks,
    )

    input_type = "image" if source.is_image else "video"
    processed_frames = 0
    annotated_media_path = None

    print(f"Input: {config.input.path}")
    print(f"Input type: {input_type}")
    print(f"Resolution: {source.frame_width}x{source.frame_height}")
    print(f"Prompts: {config.prompts}")

    try:
        if (
            not source.is_image
            and config.output.save_annotated_media
        ):
            annotated_media_path = exporter.open_video(
                filename="annotated_video.mp4",
                fps=source.fps,
                frame_size=source.frame_size,
            )

        for frame_id, frame in source:
            result, annotated_frame = pipeline.process_frame(
                frame_id,
                frame,
            )

            exporter.add_frame_result(result)

            print(
                f"Frame {frame_id}: "
                f"{len(result.detections)} detection(s), "
                f"processing={result.total_time_ms:.1f} ms"
            )

            if (
                source.is_image
                and annotated_frame is not None
                and config.output.save_annotated_media
            ):
                annotated_media_path = exporter.save_image(
                    annotated_frame,
                    filename="annotated_image.png",
                )

            if (
                not source.is_image
                and annotated_frame is not None
                and config.output.save_annotated_media
            ):
                exporter.write_video_frame(annotated_frame)

            processed_frames += 1

            if (
                args.max_frames is not None
                and processed_frames >= args.max_frames
            ):
                break

        input_info = {
            "path": str(config.input.path),
            "type": input_type,
            "resolution": {
                "width": source.frame_width,
                "height": source.frame_height,
            },
            "source_fps": source.fps,
        }

        model_info = {
            "detector": config.models.grounding_dino_model_id,
            "segmenter": config.models.sam_checkpoint.name,
        }

        json_path = exporter.write_json(
            input_info=input_info,
            model_info=model_info,
            hardware_info=metrics.hardware_info(),
            performance=metrics.summary_dict(),
        )

        print("-" * 50)
        print(f"Processed frames: {processed_frames}")

        if annotated_media_path is not None:
            print(f"Annotated media: {annotated_media_path}")

        print(f"Structured results: {json_path}")
        print(f"Performance: {metrics.summary_dict()}")

    finally:
        source.release()
        exporter.close_video()


if __name__ == "__main__":
    main()