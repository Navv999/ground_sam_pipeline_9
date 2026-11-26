from __future__ import annotations

import time

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from torchvision.ops import batched_nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import ModelConfig, ThresholdConfig
from src.schemas import Detection


class GroundedSamInferencer:
    """Prompt-driven detection with Grounding DINO and SAM segmentation."""

    def __init__(
        self,
        model_config: ModelConfig,
        thresholds: ThresholdConfig,
        prompts: list[str],
    ) -> None:
        self.device = model_config.device
        self.thresholds = thresholds
        self.prompts = prompts

        print("Loading Grounding DINO...")
        self.processor = AutoProcessor.from_pretrained(
            model_config.grounding_dino_model_id
        )

        self.grounding_dino = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                model_config.grounding_dino_model_id
            )
            .to(self.device)
            .eval()
        )

        print("Loading SAM...")
        sam = sam_model_registry[model_config.sam_model_type](
            checkpoint=str(model_config.sam_checkpoint)
        )
        sam.to(device=self.device)

        self.sam_predictor = SamPredictor(sam)

    def predict(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[Detection], float, float]:
        """
        Return detections, Grounding DINO time, and SAM time.

        Timings are in milliseconds.
        """

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        inputs = self.processor(
            images=image,
            text=[self.prompts],
            return_tensors="pt",
        ).to(self.device)

        self._synchronize()
        grounding_start = time.perf_counter()

        with torch.inference_mode():
            outputs = self.grounding_dino(**inputs)

        self._synchronize()
        grounding_time_ms = (time.perf_counter() - grounding_start) * 1000

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.thresholds.box,
            text_threshold=self.thresholds.text,
            target_sizes=[image.size[::-1]],
        )[0]

        boxes = results["boxes"]
        scores = results["scores"]
        labels = results["text_labels"]

        boxes, scores, labels = self._apply_class_aware_nms(
            boxes,
            scores,
            labels,
        )

        if len(boxes) == 0:
            return [], grounding_time_ms, 0.0

        self._synchronize()
        segmentation_start = time.perf_counter()

        self.sam_predictor.set_image(frame_rgb)

        input_boxes = boxes.to(
            device=self.device,
            dtype=torch.float32,
        )

        transformed_boxes = self.sam_predictor.transform.apply_boxes_torch(
            input_boxes,
            frame_rgb.shape[:2],
        )

        masks, _, _ = self.sam_predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False,
        )

        self._synchronize()
        segmentation_time_ms = (
            time.perf_counter() - segmentation_start
        ) * 1000

        detections: list[Detection] = []

        for instance_id, (box, score, label, mask) in enumerate(
            zip(boxes, scores, labels, masks)
        ):
            detections.append(
                Detection(
                    instance_id=instance_id,
                    label=label,
                    confidence=float(score),
                    bbox=[float(value) for value in box.tolist()],
                    mask=mask[0].detach().cpu().numpy().astype(bool),
                )
            )

        return detections, grounding_time_ms, segmentation_time_ms

    def _apply_class_aware_nms(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Remove duplicate boxes without suppressing different classes."""

        if len(boxes) == 0:
            return boxes, scores, labels

        label_to_id = {
            label: index
            for index, label in enumerate(sorted(set(labels)))
        }

        label_ids = torch.tensor(
            [label_to_id[label] for label in labels],
            dtype=torch.int64,
        )

        keep_indices = batched_nms(
            boxes,
            scores,
            label_ids,
            self.thresholds.nms_iou,
        ).tolist()

        return (
            boxes[keep_indices],
            scores[keep_indices],
            [labels[index] for index in keep_indices],
        )

    def _synchronize(self) -> None:
        """Wait for queued GPU work before measuring elapsed time."""

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()