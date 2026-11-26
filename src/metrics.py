from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from src.schemas import FrameResult


@dataclass
class PerformanceSummary:
    frames_processed: int
    average_inference_time_ms: float
    average_fps: float
    peak_gpu_memory_mb: float | None


class MetricsTracker:
    """Collect run-level performance metrics."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.frame_count = 0
        self.total_processing_time_ms = 0.0
        self.total_inference_time_ms = 0.0

        self.track_gpu_memory = (
            device.startswith("cuda")
            and torch.cuda.is_available()
        )

    def start(self) -> None:
        if self.track_gpu_memory:
            torch.cuda.reset_peak_memory_stats()

    def record(self, result: FrameResult) -> None:
        self.frame_count += 1

        self.total_processing_time_ms += result.total_time_ms

        self.total_inference_time_ms += (
            result.grounding_time_ms
            + result.segmentation_time_ms
        )

    def summary(self) -> PerformanceSummary:
        if self.frame_count == 0:
            return PerformanceSummary(
                frames_processed=0,
                average_inference_time_ms=0.0,
                average_fps=0.0,
                peak_gpu_memory_mb=None,
            )

        average_processing_time_ms = (
            self.total_processing_time_ms / self.frame_count
        )

        peak_gpu_memory_mb = None

        if self.track_gpu_memory:
            peak_gpu_memory_mb = round(
                torch.cuda.max_memory_allocated() / (1024 * 1024),
                2,
            )

        return PerformanceSummary(
            frames_processed=self.frame_count,
            average_inference_time_ms=round(
                self.total_inference_time_ms / self.frame_count,
                2,
            ),
            average_fps=round(
                1000.0 / average_processing_time_ms,
                2,
            ),
            peak_gpu_memory_mb=peak_gpu_memory_mb,
        )

    def summary_dict(self) -> dict:
        return asdict(self.summary())

    def hardware_info(self) -> dict:
        info = {
            "device": self.device,
            "pytorch_version": torch.__version__,
        }

        if self.track_gpu_memory:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda

        return info