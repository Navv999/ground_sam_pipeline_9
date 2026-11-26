from __future__ import annotations

import argparse

from src.config_parser import load_config
from src.exporter import OutputExporter
from src.inference import GroundedSamInferencer
from src.input_source import InputSource
from src.metrics import MetricsTracker
from src.pipeline import VisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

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
        create_annotations=True,
    )

    exporter = OutputExporter(
        output_dir=config.input.output_dir,
        json_filename=config.output.json_filename,
        save_masks=config.output.save_masks,
    )

    saved_image_path = None

    try:
        for frame_id, frame in source:
            result, annotated_frame = pipeline.process_frame(
                frame_id,
                frame,
            )

            exporter.add_frame_result(result)

            if annotated_frame is not None:
                saved_image_path = exporter.save_image(
                    annotated_frame
                )

            break

        input_info = {
            "path": str(config.input.path),
            "type": "image" if source.is_image else "video",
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
            performance=pipeline.performance_summary(),
        )

        if saved_image_path is not None:
            print(f"Saved annotated image: {saved_image_path}")

        print(f"Saved JSON output: {json_path}")

    finally:
        source.release()
        exporter.close_video()


if __name__ == "__main__":
    main()