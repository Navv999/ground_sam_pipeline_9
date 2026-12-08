from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.schemas import Detection, FrameResult


class OutputExporter:
    """Save structured JSON, binary masks, and annotated media."""

    def __init__(
        self,
        output_dir: str | Path,
        json_filename: str,
        save_masks: bool,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.json_path = self.output_dir / json_filename
        self.save_masks = save_masks
        self.frames: list[dict] = []

        self.mask_dir = self.output_dir / "masks"

        if self.save_masks:
            self.mask_dir.mkdir(parents=True, exist_ok=True)

        self.video_writer: cv2.VideoWriter | None = None

    def add_frame_result(self, result: FrameResult) -> None:
        """Convert one processed frame into a JSON-safe record."""

        self.frames.append(
            {
                "frame_id": result.frame_id,
                "processing_time_ms": round(result.total_time_ms, 2),
                "instances": [
                    self._serialize_detection(
                        detection=detection,
                        frame_id=result.frame_id,
                    )
                    for detection in result.detections
                ],
            }
        )

    def save_image(
        self,
        image_bgr: np.ndarray,
        filename: str = "annotated_image.png",
    ) -> Path:
        """Save an annotated image."""

        output_path = self.output_dir / filename

        if not cv2.imwrite(str(output_path), image_bgr):
            raise RuntimeError(
                f"Failed to save image: {output_path}"
            )

        return output_path

    def open_video(
        self,
        filename: str,
        fps: float,
        frame_size: tuple[int, int],
    ) -> Path:
        """Create an MP4 writer for annotated video frames."""

        output_path = self.output_dir / filename

        if fps <= 0:
            fps = 30.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.video_writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            frame_size,
        )

        if not self.video_writer.isOpened():
            raise RuntimeError(
                f"Failed to open video writer: {output_path}"
            )

        return output_path

    def write_video_frame(self, frame_bgr: np.ndarray) -> None:
        """Append one annotated BGR frame to the output video."""

        if self.video_writer is None:
            raise RuntimeError(
                "Video writer has not been initialized."
            )

        self.video_writer.write(frame_bgr)

    def close_video(self) -> None:
        """Release the output video safely."""

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

    def write_json(
        self,
        frame_size: tuple[int, int],
        performance: dict,
        hardware: dict,
        models: dict,
    ) -> Path:
        """Write input resolution, frame results, and required metrics."""

        width, height = frame_size
        payload = {
            "input": {"resolution": {"width": width, "height": height}},
            "models": models,
            "hardware": hardware,
            "performance": {
                "average_fps": performance["average_fps"],
                "average_inference_time_ms": performance["average_inference_time_ms"],
                "peak_gpu_memory_mb": performance["peak_gpu_memory_mb"],
            },
            "frames": self.frames,
        }

        with self.json_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        return self.json_path

    def _serialize_detection(
        self,
        detection: Detection,
        frame_id: int,
    ) -> dict:
        """Convert one Detection object into a JSON-safe dictionary."""

        record = {
            "instance_id": detection.instance_id,
            "label": detection.label,
            "confidence": round(detection.confidence, 4),
            "bbox_xyxy": [
                round(value, 2)
                for value in detection.bbox
            ],
        }

        if self.save_masks and detection.mask is not None:
            record["mask_reference"] = self._save_mask(
                mask=detection.mask,
                frame_id=frame_id,
                instance_id=detection.instance_id,
            )

        return record

    def _save_mask(
        self,
        mask: np.ndarray,
        frame_id: int,
        instance_id: int,
    ) -> str:
        """Save one binary mask and return its output-relative path."""

        filename = (
            f"frame_{frame_id:06d}"
            f"_instance_{instance_id:03d}.png"
        )

        mask_path = self.mask_dir / filename

        binary_mask = (
            np.asarray(mask, dtype=np.uint8) * 255
        )

        if not cv2.imwrite(str(mask_path), binary_mask):
            raise RuntimeError(
                f"Failed to save mask: {mask_path}"
            )

        return str(
            mask_path.relative_to(self.output_dir)
        ).replace("\\", "/")
