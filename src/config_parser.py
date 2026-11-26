from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class InputConfig:
    path: Path
    output_dir: Path


@dataclass
class ThresholdConfig:
    box: float
    text: float
    nms_iou: float


@dataclass
class ModelConfig:
    #grounding_dino_config: Path
    grounding_dino_model_id: str
    #grounding_dino_checkpoint: Path
    sam_checkpoint: Path
    sam_model_type: str
    device: str


@dataclass
class OutputConfig:
    save_annotated_media: bool
    save_masks: bool
    json_filename: str


@dataclass
class PipelineConfig:
    input: InputConfig
    prompts: list[str]
    thresholds: ThresholdConfig
    models: ModelConfig
    output: OutputConfig


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load and validate the pipeline YAML configuration."""

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    if not raw.get("prompts"):
        raise ValueError("At least one prompt must be provided.")

    box_threshold = raw["thresholds"]["box"]
    text_threshold = raw["thresholds"]["text"]

    if not 0.0 <= box_threshold <= 1.0:
        raise ValueError("Box threshold must be between 0 and 1.")

    if not 0.0 <= text_threshold <= 1.0:
        raise ValueError("Text threshold must be between 0 and 1.")

    return PipelineConfig(
        input=InputConfig(
            path=Path(raw["input"]["path"]),
            output_dir=Path(raw["input"]["output_dir"]),
        ),
        prompts=raw["prompts"],
        thresholds=ThresholdConfig(
            box=box_threshold,
            text=text_threshold,
            nms_iou=raw["thresholds"]["nms_iou"],
        ),
        models=ModelConfig(
            
            grounding_dino_model_id=raw["models"]["grounding_dino_model_id"],
            sam_checkpoint=Path(raw["models"]["sam_checkpoint"]),
            sam_model_type=raw["models"]["sam_model_type"],
            device=raw["models"]["device"],
        ),
        output=OutputConfig(
            save_annotated_media=raw["output"]["save_annotated_media"],
            save_masks=raw["output"]["save_masks"],
            json_filename=raw["output"]["json_filename"],
        ),
    )