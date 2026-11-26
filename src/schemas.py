from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Detection:
    """One grounded and segmented object instance."""

    instance_id: int
    label: str
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2] in original image coordinates
    mask: Any | None = None  # numpy boolean array; encoded only when exported


@dataclass
class FrameResult:
    """All results and timings produced for a single input frame."""

    frame_id: int
    detections: list[Detection] = field(default_factory=list)
    grounding_time_ms: float = 0.0
    segmentation_time_ms: float = 0.0
    total_time_ms: float = 0.0


