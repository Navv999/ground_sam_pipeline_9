from __future__ import annotations

import time
import cv2
import numpy as np
import torch

from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from torchvision.ops import batched_nms, box_convert
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import ModelConfig, ThresholdConfig
from src.schemas import Detection


class GroundedSamInferencer:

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

        frame_rgb = cv2.cvtColor(
            frame_bgr, cv2.COLOR_BGR2RGB
        )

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

        grounding_time_ms = (
            time.perf_counter() - grounding_start
        ) * 1000

        # Custom prompt-level post-processing

        boxes, scores, labels = self._extract_prompt_labels(
            outputs,
            inputs,
            image.size,
        )

        # Class-aware NMS

        boxes, scores, labels = self._apply_class_aware_nms(
            boxes,
            scores,
            labels,
        )

        if len(boxes) == 0:
            return [], grounding_time_ms, 0.0

        # SAM segmentation

        self._synchronize()

        segmentation_start = time.perf_counter()

        self.sam_predictor.set_image(frame_rgb)

        input_boxes = boxes.to(
            device=self.device,
            dtype=torch.float32,
        )

        transformed_boxes = (
            self.sam_predictor.transform.apply_boxes_torch(
                input_boxes,
                frame_rgb.shape[:2],
            )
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
                    bbox=[
                        float(value)
                        for value in box.tolist()
                    ],
                    mask=(
                        mask[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(bool)
                    ),
                )
            )

        return (
            detections,
            grounding_time_ms,
            segmentation_time_ms,
        )

    def _extract_prompt_labels(
        self,
        outputs,
        inputs,
        image_size,
    ):

        probabilities = outputs.logits[0].sigmoid()

        token_ids = inputs.input_ids[0].tolist()

        tokenizer = self.processor.tokenizer

        dot_id = tokenizer.convert_tokens_to_ids(".")

        spans = []
        current = []

        # Identify token positions for each prompt

        for i, token in enumerate(token_ids):

            if token == dot_id:

                if current:
                    spans.append(current)
                    current = []

            elif token not in tokenizer.all_special_ids:

                current.append(i)

        if current:
            spans.append(current)

        if len(spans) != len(self.prompts):

            raise ValueError(
                "Prompt token mapping mismatch: "
                f"{len(spans)} spans for "
                f"{len(self.prompts)} prompts"
            )

        if any(
            max(span) >= probabilities.shape[1]
            for span in spans
        ):
            raise ValueError("Prompt exceeds model token limit")

        # Calculate mean token score for each prompt

        prompt_scores = torch.stack(
            [
                probabilities[:, span].mean(dim=1)
                for span in spans
            ],
            dim=1,
        )

        # Select highest-scoring prompt for each box

        scores, class_ids = prompt_scores.max(dim=1)

        keep = scores > self.thresholds.box

        scores = scores[keep]

        class_ids = class_ids[keep]

        boxes = outputs.pred_boxes[0][keep]

        # Convert normalized cxcywh to xyxy

        boxes = box_convert(
            boxes,
            in_fmt="cxcywh",
            out_fmt="xyxy",
        )

        # Scale boxes to original image dimensions

        w, h = image_size

        scale = boxes.new_tensor([w, h, w, h])

        boxes = boxes * scale

        # Assign original prompt names

        labels = [
            self.prompts[i]
            for i in class_ids.tolist()
        ]

        return boxes, scores, labels

    def _apply_class_aware_nms(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:

        if len(boxes) == 0:
            return boxes, scores, labels

        label_to_id = {
            label: index
            for index, label in enumerate(
                sorted(set(labels))
            )
        }

        label_ids = torch.tensor(
            [label_to_id[label] for label in labels],
            dtype=torch.int64,
            device=boxes.device,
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

        if (
            self.device.startswith("cuda")
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize(self.device)
