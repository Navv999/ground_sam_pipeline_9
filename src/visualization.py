from __future__ import annotations

import hashlib

import cv2
import numpy as np

from src.schemas import Detection


def annotate_frame(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    mask_opacity: float = 1.0,
) -> np.ndarray:
    """Draw instance masks, boxes, class labels, and confidence scores."""

    annotated = frame_bgr.copy()

    for detection in detections:
        color = _color_for_label(detection.label)

        if detection.mask is not None:
            annotated = _overlay_mask(
                image=annotated,
                mask=detection.mask,
                color=color,
                opacity=mask_opacity,
            )

        _draw_box_and_label(
            image=annotated,
            detection=detection,
            color=color,
        )

    return annotated


def _overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    opacity: float,
) -> np.ndarray:
    """Blend one boolean instance mask over an image."""

    overlay = image.copy()
    overlay[mask] = color

    return cv2.addWeighted(overlay, opacity, image, 1 - opacity, 0)


def _draw_box_and_label(
    image: np.ndarray,
    detection: Detection,
    color: tuple[int, int, int],
) -> None:
    """Draw a detection box and readable label background."""

    x1, y1, x2, y2 = map(int, detection.bbox)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness=2,
    )

    text = f"{detection.label} {detection.confidence:.2f}"

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        1,
    )

    label_top = max(y1 - text_height - baseline - 6, 0)

    cv2.rectangle(
        image,
        (x1, label_top),
        (x1 + text_width + 6, y1),
        color,
        thickness=-1,
    )

    cv2.putText(
        image,
        text,
        (x1 + 3, y1 - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )


def _color_for_label(label: str) -> tuple[int, int, int]:
    """Generate one stable OpenCV BGR color for each class label."""

    digest = hashlib.md5(label.encode("utf-8")).digest()

    return (
        80 + digest[0] % 176,
        80 + digest[1] % 176,
        80 + digest[2] % 176,
    )