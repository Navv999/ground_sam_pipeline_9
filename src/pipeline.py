from __future__ import annotations

import time

import numpy as np

from src.inference import GroundedSamInferencer
from src.metrics import MetricsTracker
from src.schemas import FrameResult
from src.visualization import annotate_frame


class VisionPipeline:
    """Coordinate inference, visualization, and per-frame metrics."""

    def __init__(
        self,
        inferencer: GroundedSamInferencer,
        metrics: MetricsTracker,
        create_annotations: bool = True,
    ) -> None:
        self.inferencer = inferencer
        self.metrics = metrics
        self.create_annotations = create_annotations

    def process_frame(
        self,
        frame_id: int,
        frame_bgr: np.ndarray,
    ) -> tuple[FrameResult, np.ndarray | None]:
        """
        Process one OpenCV BGR frame.

        Returns:
            FrameResult: structured detections and timing data.
            Annotated frame, or None if annotations are disabled.
        """

        frame_start = time.perf_counter()

        detections, grounding_time_ms, segmentation_time_ms = (
            self.inferencer.predict(frame_bgr)
        )

        annotated_frame = None

        if self.create_annotations:
            annotated_frame = annotate_frame(
                frame_bgr,
                detections,
            )

        total_time_ms = (time.perf_counter() - frame_start) * 1000

        result = FrameResult(
            frame_id=frame_id,
            detections=detections,
            grounding_time_ms=grounding_time_ms,
            segmentation_time_ms=segmentation_time_ms,
            total_time_ms=total_time_ms,
        )

        self.metrics.record(result)

        return result, annotated_frame

    def performance_summary(self) -> dict:
        """Return JSON-ready aggregate performance data."""

        return self.metrics.summary_dict()