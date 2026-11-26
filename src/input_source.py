from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InputSource:
    """Read either one image or a recorded video as BGR OpenCV frames."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

        if not self.path.exists():
            raise FileNotFoundError(f"Input file not found: {self.path}")

        self.is_image = self.path.suffix.lower() in IMAGE_EXTENSIONS
        self.capture: cv2.VideoCapture | None = None
        self._image: np.ndarray | None = None

        self.fps: float = 0.0
        self.frame_width: int = 0
        self.frame_height: int = 0

        self._open()

    def _open(self) -> None:
        if self.is_image:
            self._image = cv2.imread(str(self.path))

            if self._image is None:
                raise ValueError(f"Unable to read image: {self.path}")

            self.frame_height, self.frame_width = self._image.shape[:2]
            self.fps = 0.0
            return

        self.capture = cv2.VideoCapture(str(self.path))

        if not self.capture.isOpened():
            raise ValueError(f"Unable to open video: {self.path}")

        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        if self.is_image:
            assert self._image is not None
            yield 0, self._image
            return

        assert self.capture is not None

        frame_id = 0
        while True:
            success, frame = self.capture.read()

            if not success:
                break

            yield frame_id, frame
            frame_id += 1

    def release(self) -> None:
        """Release the OpenCV video handle when processing is complete."""

        if self.capture is not None:
            self.capture.release()

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return frame dimensions as (width, height)."""

        return self.frame_width, self.frame_height