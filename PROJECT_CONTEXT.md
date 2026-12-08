# Project context: configurable vision pipeline

This is a point-in-time handoff for development and debugging. Source listings below are authoritative for this snapshot. The application uses Grounding DINO and original SAM via PyTorch; it is not a TensorRT implementation. Third-party repositories, datasets, caches, generated outputs, and model binaries are excluded from the source listings.

## Project structure

```text
CV_Pipeline/
├── main.py                      # application entry point
├── evaluate_coco.py             # COCO box and mask evaluation
├── download_coco_sample.py      # downloads selected COCO validation images
├── configs/config_1.yaml
├── src/                         # configuration, schemas, input, inference, pipeline, visualization, metrics, export
├── testing/                     # optional test directory
├── test_*.py                    # manual smoke-test scripts
├── Data/                        # inputs and COCO data
├── models/                      # local weights
├── outputs/                     # generated results
├── Readme.md
└── requirements.txt
```

Exact project-owned Python and YAML files included in this snapshot:

- `configs/config_1.yaml`
- `download_coco_sample.py`
- `evaluate_coco.py`
- `main.py`
- `src/__init__.py`
- `src/config_parser.py`
- `src/exporter.py`
- `src/inference.py`
- `src/input_source.py`
- `src/metrics.py`
- `src/pipeline.py`
- `src/schemas.py`
- `src/visualization.py`
- `test_env.py`
- `test_exp.py`
- `test_gnd_sm.py`
- `test_ground_Dino.py`
- `test_inf.py`
- `test_pipeline.py`
- `test_sam.py`

## Execution flow

1. `main.py` parses `--config` and optional `--max-frames`, and `load_config` reads YAML into dataclasses.
2. `InputSource` opens an image or video and yields `(frame_id, BGR frame)`.
3. `GroundedSamInferencer` loads the configured Hugging Face detector and SAM checkpoint once.
4. For each frame, `VisionPipeline.process_frame` times inference and optional annotation. Grounding DINO detects text-prompted objects; class-aware NMS filters boxes; SAM predicts an instance mask for each retained box. Results become `Detection` and `FrameResult` objects.
5. `MetricsTracker` accumulates per-frame timing. `OutputExporter` saves binary mask PNGs and annotated image/video, then writes frame records, model/hardware metadata, and performance to JSON. The input and video writer are released in `finally`.
6. `evaluate_coco.py` separately loads COCO annotations, runs the same inferencer, converts masks to COCO RLE, and computes bounding-box and mask AP. It selects categories and paths from constants in that file, not YAML prompts.

## Dependencies and model configuration

The code imports Python packages including PyTorch, torchvision, NumPy, OpenCV, Pillow, PyYAML, Transformers, Segment Anything and pycocotools (for COCO). See the included configuration and `requirements.txt` below. That file is a package-list-style snapshot rather than a verified pip requirements file. CUDA-enabled PyTorch must match the target system. Grounding DINO uses `IDEA-Research/grounding-dino-tiny`; SAM uses `vit_b` and `models/sam_vit_b_01ec64.pth`. The former downloads via Hugging Face or can use a compatible local directory; SAM requires a matching local checkpoint. Confirm model paths and installed versions on the target machine.

## Recent modifications and validation

- Main JSON export was updated to include configured model details and hardware details; PyTorch version was removed from the hardware dictionary. Syntax was checked, but a fresh inference run verifying those JSON fields was not recorded.
- README setup and sample JSON were updated; repeated-run overwrite behavior is documented.
- User reported a 10-frame video smoke test with approximately 1.17 processing FPS, 822 ms average measured inference time and approximately 3504 MiB peak PyTorch allocation on an RTX 5050 laptop GPU at 540 x 960 input.
- User reported a 20-image COCO smoke test with person/car/dog prompts: box mAP 0.484, mask mAP 0.400, about 0.98 evaluation-loop images/s. These numbers are preliminary, not a full benchmark.

## Known issues and pending tasks

- LVIS and YCB evaluation are not implemented. Confirm dataset versions, splits and instance annotation conventions before implementing them.
- The current YAML prompt list contains `apple , Brown Table` as one list item. Use separate YAML items for separate prompts.
- Main processing FPS excludes source reading and output writing. Grounding DINO and SAM stage timers have different boundaries. Warm-up and full-run throughput should be measured separately; PyTorch allocation is not total GPU memory.
- Hardware helper uses CUDA device index 0; synchronization and memory counters also use the current default device, so multi-GPU selection needs review.
- Reusing an output directory overwrites matching files and can leave stale unreferenced masks. Instance IDs are per-frame, not persistent tracking IDs.
- COCO testing used a small sorted subset and exact text-to-category matching. Report category coverage, prompts, thresholds, image count and model versions; review class mapping and low-confidence filtering before benchmark claims.
- README architecture diagram and install steps need reconciliation with current code and verified dependencies; requirements.txt is not ready for `pip install -r` as-is.
- Config validation is partial; NMS IoU is not checked. CLI does not offer prompt/threshold overrides. Long videos accumulate frame metadata in memory and can generate many mask files.
- Pose estimation, tracking, model-agnostic backend selection, TensorRT and LVIS/YCB validation are not implemented.

## Run commands

Run from the project root with a configured Python environment and valid model/input paths:

```text
python main.py --config configs/config_1.yaml
python main.py --config configs/config_1.yaml --max-frames 10
python download_coco_sample.py
python evaluate_coco.py
```

The sample downloader and COCO evaluator require the annotation and image paths declared at the top of each file. Configure an empty/new output directory per run to preserve existing outputs. Download access, dataset licensing, and available dependencies depend on the execution environment.

## Dependency snapshot

```text
accelerate             1.15.0
annotated-doc          0.0.6
annotated-types        0.8.0
anyio                  4.12.1
brotlicffi             1.2.0.0
certifi                2026.1.4
cffi                   2.0.0
charset-normalizer     3.4.4
click                  8.5.1
colorama               0.4.6
coloredlogs            15.0.1
contourpy              1.3.2
cuda-toolkit           13.1.1
cycler                 0.12.1
einops                 0.8.2
exceptiongroup         1.3.1
filelock               3.20.3
flatbuffers            25.12.19
fonttools              4.61.1
fsspec                 2026.1.0
gmpy2                  2.2.2
h11                    0.16.0
hf-xet                 1.8.0
httpcore               1.0.9
httpcore2              2.14.0
httpx                  0.28.1
httpx2                 2.14.0
huggingface_hub        2.4.0
humanfriendly          10.0
idna                   3.20
Jinja2                 3.1.6
kiwisolver             1.4.9
markdown-it-py         4.0.0
MarkupSafe             3.0.2
matplotlib             3.10.8
mdurl                  0.1.2
mkl_fft                1.3.11
mkl_random             1.2.8
mkl-service            2.4.0
ml_dtypes              0.5.4
mpmath                 1.3.0
networkx               3.4.2
numpy                  2.0.1
nvidia-cuda-runtime    13.1.80
onnx                   1.20.1
onnx-simplifier        0.4.36
onnxruntime-gpu        1.23.2
onnxslim               0.1.82
opencv-python          4.13.0.90
packaging              25.0
pdf2image              1.17.0
pillow                 12.3.0
pip                    25.3
polars                 1.37.1
polars-runtime-32      1.37.1
polygraphy             0.49.26
protobuf               6.33.4
psutil                 7.2.1
pycocotools            2.0.11
pycparser              2.23
pydantic               2.14.4
pydantic_core          2.50.5
Pygments               2.19.2
pyparsing              3.3.2
pyreadline3            3.5.4
PySocks                1.7.1
pytesseract            0.3.13
python-dateutil        2.9.0.post0
PyYAML                 6.0.3
regex                  2026.1.15
requests               2.32.5
rich                   14.3.1
safetensors            0.8.0
scipy                  1.15.3
segment_anything       1.0
setuptools             80.10.1
shellingham            1.5.4
six                    1.17.0
sympy                  1.14.0
tensorrt               10.14.1.48.post1
tensorrt_cu13          10.14.1.48.post1
tensorrt_cu13_bindings 10.14.1.48.post1
tensorrt_cu13_libs     10.14.1.48.post1
timm                   1.0.24
tokenizers             0.23.3
tomli                  2.5.0
torch                  2.11.0.dev20260205+cu128
torchaudio             2.11.0.dev20260205+cu128
torchvision            0.25.0.dev20260205+cu128
tqdm                   4.67.3
transformers           5.20.2
truststore             0.10.5
typer                  0.29.1
typer-slim             0.21.1
typing_extensions      4.16.0
typing-inspection      0.4.5
ultralytics            8.4.8
ultralytics-thop       2.0.18
urllib3                2.6.3
wheel                  0.46.3
win_inet_pton          1.1.0
```

## Source files

### `configs/config_1.yaml`

```yaml
input:
  path: Data/test_vid_1.mp4
  output_dir: outputs/run_02

prompts:
  - apple , Brown Table

thresholds:
  box: 0.35
  text: 0.25
  nms_iou: 0.50

models:
  #grounding_dino_config: models/GroundingDINO_SwinT_OGC.py
  #grounding_dino_checkpoint: models/groundingdino_swint_ogc.pth
  grounding_dino_model_id: IDEA-Research/grounding-dino-tiny
  sam_checkpoint: models/sam_vit_b_01ec64.pth
  sam_model_type: vit_b
  device: cuda

output:
  save_annotated_media: true
  save_masks: true
  json_filename: detections.json
```

### `download_coco_sample.py`

```python
import json
import urllib.request
from pathlib import Path


ANNOTATION_FILE = Path(
    "Data/coco/val2017/annotations/instances_val2017.json"
)
IMAGE_DIR = Path("Data/coco/val2017")
MAX_IMAGES = 20


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
        annotations = json.load(file)

    # Matches the sorted image-ID selection in evaluate_coco.py.
    images = sorted(
        annotations["images"],
        key=lambda image: image["id"],
    )[:MAX_IMAGES]

    for index, image in enumerate(images, start=1):
        output_path = IMAGE_DIR / image["file_name"]

        if output_path.exists():
            print(f"[{index}/{len(images)}] Already exists: {output_path}")
            continue

        url = (
            "http://images.cocodataset.org/val2017/"
            + image["file_name"]
        )

        print(f"[{index}/{len(images)}] Downloading {image['file_name']}")
        urllib.request.urlretrieve(url, output_path)

    print(f"Sample images are ready in: {IMAGE_DIR}")


if __name__ == "__main__":
    main()
```

### `evaluate_coco.py`

```python
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.config_parser import load_config
from src.inference import GroundedSamInferencer


# ------------------------------------------------------------
# Evaluation settings: edit these for your dataset and run.
# ------------------------------------------------------------

CONFIG_FILE = Path("configs/config_1.yaml")

IMAGE_DIR = Path("Data/coco/val2017")
ANNOTATION_FILE = Path(
    "Data/coco/val2017/annotations/instances_val2017.json"
)

OUTPUT_DIR = Path("outputs/coco_evaluation")

CATEGORIES = ["person", "car", "dog"]

# Set to None to evaluate all selected images.
MAX_IMAGES = 20


def match_category(
    predicted_label: str,
    category_ids: dict[str, int],
) -> int | None:
    """Map a predicted text label to one configured COCO category."""

    normalized = predicted_label.strip().lower()
    return category_ids.get(normalized)


def encode_mask(mask: np.ndarray) -> dict:
    """Convert a binary mask into the COCO evaluator's RLE format."""

    binary_mask = np.asfortranarray(mask.astype(np.uint8))
    encoded = mask_utils.encode(binary_mask)

    # JSON cannot serialize bytes.
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def evaluate_predictions(
    ground_truth: COCO,
    predictions: list[dict],
    image_ids: list[int],
    category_ids: list[int],
    evaluation_type: str,
) -> dict:
    """Run COCO evaluation for bounding boxes or segmentation masks."""

    if not predictions:
        return {
            "status": "no_predictions",
            "message": "No predictions were available for evaluation.",
            "metrics": None,
        }

    results = ground_truth.loadRes(predictions)

    evaluator = COCOeval(
        ground_truth,
        results,
        iouType=evaluation_type,
    )
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = category_ids

    # Capture the standard COCO summary for inclusion in the report.
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    print(output.getvalue())

    return {
        "status": "completed",
        "metrics": {
            "map_iou_50_95": float(evaluator.stats[0]),
            "ap_iou_50": float(evaluator.stats[1]),
            "ap_iou_75": float(evaluator.stats[2]),
        },
        "coco_summary": output.getvalue(),
    }


def main() -> None:
    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(
            f"COCO annotation file not found: {ANNOTATION_FILE}"
        )

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"COCO image directory not found: {IMAGE_DIR}"
        )

    if MAX_IMAGES is not None and MAX_IMAGES <= 0:
        raise ValueError("MAX_IMAGES must be positive or None.")

    config = load_config(CONFIG_FILE)
    device = torch.device(config.models.device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading COCO annotations...")
    ground_truth = COCO(str(ANNOTATION_FILE))

    # Resolve category names to the IDs used in COCO annotations.
    all_categories = ground_truth.loadCats(ground_truth.getCatIds())
    available_categories = {
        category["name"].lower(): category["id"]
        for category in all_categories
    }

    requested_categories = [name.strip().lower() for name in CATEGORIES]

    missing = [
        name
        for name in requested_categories
        if name not in available_categories
    ]
    if missing:
        raise ValueError(f"Categories not found in COCO: {missing}")

    category_ids_by_name = {
        name: available_categories[name]
        for name in requested_categories
    }
    selected_category_ids = list(category_ids_by_name.values())

    # Include images even when they contain none of the selected categories.
    # This allows false positives on those images to be counted.
    image_ids = sorted(ground_truth.getImgIds())

    if MAX_IMAGES is not None:
        image_ids = image_ids[:MAX_IMAGES]

    if not image_ids:
        raise ValueError("No images were selected for evaluation.")

    print(f"Selected images: {len(image_ids)}")
    print(f"Categories: {requested_categories}")
    print("Loading inference models...")

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=requested_categories,
    )

    use_cuda = device.type == "cuda" and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.synchronize(device)
        # Reset after loading models: the peak includes loaded PyTorch
        # allocations and inference allocations for this evaluation.
        torch.cuda.reset_peak_memory_stats(device)

    box_predictions: list[dict] = []
    mask_predictions: list[dict] = []

    total_inference_ms = 0.0
    unmatched_labels: dict[str, int] = {}

    # End-to-end timing here covers image loading, inference, and conversion
    # to COCO predictions. It excludes model loading and COCO metric calculation.
    run_start = time.perf_counter()

    for index, image_id in enumerate(image_ids, start=1):
        image_info = ground_truth.loadImgs([image_id])[0]
        image_path = IMAGE_DIR / image_info["file_name"]

        frame = cv2.imread(str(image_path))

        if frame is None:
            raise RuntimeError(f"Unable to read image: {image_path}")

        detections, grounding_ms, sam_ms = inferencer.predict(frame)
        total_inference_ms += grounding_ms + sam_ms

        for detection in detections:
            category_id = match_category(
                detection.label,
                category_ids_by_name,
            )

            if category_id is None:
                unmatched_labels[detection.label] = (
                    unmatched_labels.get(detection.label, 0) + 1
                )
                continue

            x1, y1, x2, y2 = detection.bbox

            # COCO uses [x, y, width, height].
            bbox = [
                float(x1),
                float(y1),
                float(max(0.0, x2 - x1)),
                float(max(0.0, y2 - y1)),
            ]

            if bbox[2] == 0.0 or bbox[3] == 0.0:
                continue

            box_predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "score": float(detection.confidence),
                }
            )

            if detection.mask is not None:
                if detection.mask.shape != frame.shape[:2]:
                    raise ValueError(
                        f"Mask dimensions do not match image {image_id}."
                    )

                # Keep segmentation predictions separate from boxes:
                # COCO derives segmentation area from the mask.
                mask_predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": category_id,
                        "segmentation": encode_mask(detection.mask),
                        "score": float(detection.confidence),
                    }
                )

        print(
            f"[{index}/{len(image_ids)}] "
            f"{image_info['file_name']}: "
            f"{len(detections)} detection(s)"
        )

    if use_cuda:
        torch.cuda.synchronize(device)

    elapsed_seconds = time.perf_counter() - run_start

    peak_gpu_memory_mb = None
    gpu_name = None

    if use_cuda:
        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        )
        gpu_name = torch.cuda.get_device_name(device)

    print("\nEvaluating bounding boxes...")
    box_results = evaluate_predictions(
        ground_truth,
        box_predictions,
        image_ids,
        selected_category_ids,
        "bbox",
    )

    print("\nEvaluating instance masks...")
    mask_results = evaluate_predictions(
        ground_truth,
        mask_predictions,
        image_ids,
        selected_category_ids,
        "segm",
    )

    report = {
        "dataset": "COCO",
        "annotation_file": str(ANNOTATION_FILE),
        "image_directory": str(IMAGE_DIR),
        "images_evaluated": len(image_ids),
        "categories": requested_categories,
        "models": {
            "detector": config.models.grounding_dino_model_id,
            "segmenter": config.models.sam_checkpoint.name,
        },
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "cuda_version": torch.version.cuda if use_cuda else None,
        },
        "performance": {
            "average_inference_time_ms": (
                total_inference_ms / len(image_ids)
            ),
            "evaluation_loop_fps": len(image_ids) / elapsed_seconds,
            "peak_pytorch_gpu_memory_mb": peak_gpu_memory_mb,
        },
        "bounding_boxes": box_results,
        "instance_masks": mask_results,
        "unmatched_predicted_labels": unmatched_labels,
    }

    report_path = OUTPUT_DIR / "coco_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"\nReport saved: {report_path}")

    if unmatched_labels:
        print(
            "Warning: some predicted labels did not exactly match the "
            f"configured COCO categories: {unmatched_labels}"
        )


if __name__ == "__main__":
    main()
```

### `main.py`

```python
from __future__ import annotations

import argparse

from src.config_parser import load_config
from src.exporter import OutputExporter
from src.inference import GroundedSamInferencer
from src.input_source import InputSource
from src.metrics import MetricsTracker
from src.pipeline import VisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configurable Grounding DINO + SAM vision pipeline."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of video frames to process.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        create_annotations=config.output.save_annotated_media,
    )

    exporter = OutputExporter(
        output_dir=config.input.output_dir,
        json_filename=config.output.json_filename,
        save_masks=config.output.save_masks,
    )

    input_type = "image" if source.is_image else "video"
    processed_frames = 0
    annotated_media_path = None

    print(f"Input: {config.input.path}")
    print(f"Input type: {input_type}")
    print(f"Resolution: {source.frame_width}x{source.frame_height}")
    print(f"Prompts: {config.prompts}")

    try:
        if (
            not source.is_image
            and config.output.save_annotated_media
        ):
            annotated_media_path = exporter.open_video(
                filename="annotated_video.mp4",
                fps=source.fps,
                frame_size=source.frame_size,
            )

        for frame_id, frame in source:
            result, annotated_frame = pipeline.process_frame(
                frame_id,
                frame,
            )

            exporter.add_frame_result(result)

            print(
                f"Frame {frame_id}: "
                f"{len(result.detections)} detection(s), "
                f"processing={result.total_time_ms:.1f} ms"
            )

            if (
                source.is_image
                and annotated_frame is not None
                and config.output.save_annotated_media
            ):
                annotated_media_path = exporter.save_image(
                    annotated_frame,
                    filename="annotated_image.png",
                )

            if (
                not source.is_image
                and annotated_frame is not None
                and config.output.save_annotated_media
            ):
                exporter.write_video_frame(annotated_frame)

            processed_frames += 1

            if (
                args.max_frames is not None
                and processed_frames >= args.max_frames
            ):
                break

        json_path = exporter.write_json(
            frame_size=source.frame_size,
            performance=metrics.summary_dict(),
            hardware=metrics.hardware_info(),
            models={
                "detector": config.models.grounding_dino_model_id,
                "segmenter": config.models.sam_checkpoint.name,
                "segmenter_type": config.models.sam_model_type,
            },
        )

        print("-" * 50)
        print(f"Processed frames: {processed_frames}")

        if annotated_media_path is not None:
            print(f"Annotated media: {annotated_media_path}")

        print(f"Structured results: {json_path}")
        print(f"Performance: {metrics.summary_dict()}")

    finally:
        source.release()
        exporter.close_video()


if __name__ == "__main__":
    main()

```

### `src/__init__.py`

```python

```

### `src/config_parser.py`

```python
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
```

### `src/exporter.py`

```python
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

```

### `src/inference.py`

```python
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
```

### `src/input_source.py`

```python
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
```

### `src/metrics.py`

```python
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
        }

        if self.track_gpu_memory:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda

        return info

```

### `src/pipeline.py`

```python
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
```

### `src/schemas.py`

```python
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



```

### `src/visualization.py`

```python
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
```

### `test_env.py`

```python
from __future__ import annotations

import argparse

import torch

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    requested_device = config.models.device

    print(f"PyTorch version: {torch.__version__}")
    print(f"Requested device: {requested_device}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "The configuration requests CUDA, but PyTorch cannot access a GPU."
        )

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)

        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU index: {device_index}")
        print(f"GPU name: {device_name}")

        tensor = torch.rand((1024, 1024), device=requested_device)
        result = tensor @ tensor
        torch.cuda.synchronize()

        print(f"GPU tensor test passed: {result.shape}")
        print(
            "Allocated GPU memory: "
            f"{torch.cuda.memory_allocated() / (1024 * 1024):.1f} MB"
        )
    else:
        tensor = torch.rand((1024, 1024))
        result = tensor @ tensor
        print(f"CPU tensor test passed: {result.shape}")


if __name__ == "__main__":
    main()
```

### `test_exp.py`

```python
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

        json_path = exporter.write_json(
            frame_size=source.frame_size,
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

```

### `test_gnd_sm.py`

```python
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import load_config
from src.schemas import Detection


def synchronize(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    device = config.models.device

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    print("Loading Grounding DINO...")
    processor = AutoProcessor.from_pretrained(
        config.models.grounding_dino_model_id
    )

    grounding_dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        config.models.grounding_dino_model_id
    ).to(device)

    grounding_dino.eval()

    print("Loading SAM...")
    sam = sam_model_registry[config.models.sam_model_type](
        checkpoint=str(config.models.sam_checkpoint)
    )
    sam.to(device=device)

    sam_predictor = SamPredictor(sam)

    inputs = processor(
        images=pil_image,
        text=[config.prompts],
        return_tensors="pt",
    ).to(device)

    synchronize(device)
    grounding_start = time.perf_counter()

    with torch.inference_mode():
        outputs = grounding_dino(**inputs)

    synchronize(device)
    grounding_time_ms = (time.perf_counter() - grounding_start) * 1000

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.thresholds.box,
        text_threshold=config.thresholds.text,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    boxes = results["boxes"]
    scores = results["scores"]
    labels = results["text_labels"]

    print(f"Grounding DINO detections: {len(boxes)}")

    if len(boxes) == 0:
        print("No objects passed the configured thresholds.")
        return

    synchronize(device)
    segmentation_start = time.perf_counter()

    sam_predictor.set_image(image_rgb)

    input_boxes = boxes.to(device=device, dtype=torch.float32)

    transformed_boxes = sam_predictor.transform.apply_boxes_torch(
        input_boxes,
        image_rgb.shape[:2],
    )

    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    synchronize(device)
    segmentation_time_ms = (time.perf_counter() - segmentation_start) * 1000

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

    annotated = image_bgr.copy()

    for detection in detections:
        overlay = annotated.copy()
        overlay[detection.mask] = (0, 255, 0)

        annotated = cv2.addWeighted(
            overlay,
            0.45,
            annotated,
            0.55,
            0,
        )

        x1, y1, x2, y2 = map(int, detection.bbox)

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        text = f"{detection.label} {detection.confidence:.2f}"

        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        print(
            f"Instance {detection.instance_id}: "
            f"{detection.label}, "
            f"confidence={detection.confidence:.3f}, "
            f"box={detection.bbox}"
        )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "grounded_sam_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Grounding DINO time: {grounding_time_ms:.1f} ms")
    print(f"SAM time: {segmentation_time_ms:.1f} ms")
    print(f"Total instances: {len(detections)}")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
```

### `test_ground_Dino.py`

```python
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image_rgb)

    print("Loading Grounding DINO processor and model...")

    processor = AutoProcessor.from_pretrained(
        config.models.grounding_dino_model_id
    )

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        config.models.grounding_dino_model_id
    )

    model.to(config.models.device)
    model.eval()

    inputs = processor(
        images=image,
        text=[config.prompts],
        return_tensors="pt",
    ).to(config.models.device)

    if config.models.device.startswith("cuda"):
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    if config.models.device.startswith("cuda"):
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start) * 1000

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.thresholds.box,
        text_threshold=config.thresholds.text,
        target_sizes=[image.size[::-1]],
    )[0]

    annotated = image_bgr.copy()

    for box, score, label in zip(
        results["boxes"],
        results["scores"],
        results["labels"],
    ):
        x1, y1, x2, y2 = map(int, box.tolist())
        text = f"{label} {score:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        print(
            f"Detected: label={label}, "
            f"confidence={score:.3f}, "
            f"box={[x1, y1, x2, y2]}"
        )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "grounding_dino_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Detections found: {len(results['boxes'])}")
    print(f"Grounding DINO time: {elapsed_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
```

### `test_inf.py`

```python
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config_parser import load_config
from src.inference import GroundedSamInferencer
from src.visualization import annotate_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    frame = cv2.imread(str(config.input.path))
    if frame is None:
        raise ValueError("This test requires an image input.")

    inferencer = GroundedSamInferencer(
        model_config=config.models,
        thresholds=config.thresholds,
        prompts=config.prompts,
    )

    detections, grounding_ms, sam_ms = inferencer.predict(frame)

    annotated = annotate_frame(frame, detections)

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "inference_module_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Detections: {len(detections)}")
    print(f"Grounding DINO time: {grounding_ms:.1f} ms")
    print(f"SAM time: {sam_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
```

### `test_pipeline.py`

```python
# from __future__ import annotations

# import argparse
# from pathlib import Path

# import cv2

# from src.config_parser import load_config
# from src.inference import GroundedSamInferencer
# from src.input_source import InputSource
# from src.metrics import MetricsTracker
# from src.pipeline import VisionPipeline


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config", required=True)
#     args = parser.parse_args()

#     config = load_config(args.config)

#     source = InputSource(config.input.path)

#     inferencer = GroundedSamInferencer(
#         model_config=config.models,
#         thresholds=config.thresholds,
#         prompts=config.prompts,
#     )

#     metrics = MetricsTracker(config.models.device)
#     metrics.start()

#     pipeline = VisionPipeline(
#         inferencer=inferencer,
#         metrics=metrics,
#         create_annotations=config.output.save_annotated_media,
#     )

#     try:
#         for frame_id, frame in source:
#             result, annotated_frame = pipeline.process_frame(
#                 frame_id,
#                 frame,
#             )

#             print(
#                 f"Frame {result.frame_id}: "
#                 f"{len(result.detections)} detection(s), "
#                 f"total={result.total_time_ms:.1f} ms"
#             )

#             if annotated_frame is not None:
#                 output_dir = Path(config.input.output_dir)
#                 output_dir.mkdir(parents=True, exist_ok=True)

#                 output_path = output_dir / "pipeline_smoke_test.png"
#                 cv2.imwrite(str(output_path), annotated_frame)

#                 print(f"Saved result: {output_path}")

#             break

#         print("Performance summary:")
#         print(pipeline.performance_summary())

#     finally:
#         source.release()


# if __name__ == "__main__":
#     main()/






from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config_parser import load_config
from src.inference import GroundedSamInferencer
from src.input_source import InputSource
from src.metrics import MetricsTracker
from src.pipeline import VisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=3,
        help="Maximum frames to process.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames while processing.",
    )

    parser.add_argument(
        "--save-preview",
        action="store_true",
        help="Save annotated test frames as PNG files.",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    source = InputSource(config.input.path)

    input_type = "image" if source.is_image else "video"

    print(f"Input type: {input_type}")
    print(f"Frame size: {source.frame_size}")
    print(f"Source FPS: {source.fps:.2f}")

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

    processed_frames = 0

    try:
        for frame_id, frame in source:
            result, annotated_frame = pipeline.process_frame(
                frame_id,
                frame,
            )

            print(
                f"Frame {result.frame_id}: "
                f"{len(result.detections)} detection(s), "
                f"grounding={result.grounding_time_ms:.1f} ms, "
                f"sam={result.segmentation_time_ms:.1f} ms, "
                f"total={result.total_time_ms:.1f} ms"
            )

            if annotated_frame is not None and args.save_preview:
                preview_dir = (
                    Path(config.input.output_dir) / "preview_frames"
                )
                preview_dir.mkdir(parents=True, exist_ok=True)

                preview_path = (
                    preview_dir / f"frame_{frame_id:06d}.png"
                )

                cv2.imwrite(str(preview_path), annotated_frame)
                print(f"Saved preview: {preview_path}")

            if annotated_frame is not None and args.show:
                cv2.imshow("Grounded SAM Preview", annotated_frame)

                delay = 0 if source.is_image else 1
                key = cv2.waitKey(delay) & 0xFF

                if key == ord("q"):
                    print("Preview stopped by user.")
                    break

            processed_frames += 1

            if processed_frames >= args.max_frames:
                break

        print("-" * 50)
        print(f"Processed frames: {processed_frames}")
        print("Performance summary:")
        print(pipeline.performance_summary())

    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

### `test_sam.py`

```python
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--box",
        nargs=4,
        type=float,
        required=True,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Bounding box around the target object in pixel coordinates.",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    image_path = Path(config.input.path)
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    if not image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise ValueError("This SAM smoke test accepts an image, not a video.")

    print("Loading SAM model...")

    sam = sam_model_registry[config.models.sam_model_type](
        checkpoint=str(config.models.sam_checkpoint)
    )
    sam.to(device=config.models.device)

    predictor = SamPredictor(sam)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    torch.cuda.synchronize()
    start = time.perf_counter()

    predictor.set_image(image_rgb)

    masks, scores, _ = predictor.predict(
        box=np.array(args.box),
        multimask_output=False,
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    mask = masks[0]
    score = float(scores[0])

    annotated = image_bgr.copy()
    overlay = image_bgr.copy()
    overlay[mask] = (0, 255, 0)

    annotated = cv2.addWeighted(
        overlay,
        0.45,
        annotated,
        0.55,
        0,
    )

    x1, y1, x2, y2 = map(int, args.box)

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    output_dir = Path(config.input.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "sam_smoke_test.png"
    cv2.imwrite(str(output_path), annotated)

    print(f"Mask shape: {mask.shape}")
    print(f"Mask score: {score:.3f}")
    print(f"SAM time: {elapsed_ms:.1f} ms")
    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
```



```mermaid
flowchart TD
    C["Configuration · YAML<br/>Prompts, thresholds, model settings,<br/>device and input/output paths"]

    I["InputSource · input_source.py<br/>Image or recorded video<br/>Yields frame_id and BGR frame<br/>Frame: NumPy array H × W × 3"]

    P["VisionPipeline · pipeline.py<br/>Starts frame-processing timer"]

    D["Grounding DINO · inference.py<br/>Input: RGB frame + text prompts<br/>Output: labels, scores and boxes<br/>Box: [x1, y1, x2, y2] in frame pixels"]

    N["Class-aware NMS · inference.py<br/>Filters overlapping duplicate boxes<br/>within the same predicted label"]

    S["SAM · inference.py<br/>Input: RGB frame + retained boxes<br/>Output: boolean mask per box<br/>Mask: H × W"]

    R["FrameResult · schemas.py<br/>frame_id + Detection objects<br/>Grounding DINO, SAM and frame timings"]

    V["Visualization · visualization.py<br/>Frame + detections<br/>Draws masks, boxes and labels"]

    M["MetricsTracker · metrics.py<br/>Accumulates frame timings<br/>Calculates average inference time,<br/>processing FPS and peak GPU allocation"]

    E["OutputExporter · exporter.py<br/>Receives frame results,<br/>annotated frames and metrics"]

    A["Visual output<br/>Annotated image or video"]

    J["Machine-readable output<br/>detections.json + binary mask PNGs<br/>JSON references each instance mask"]

    C --> I
    C --> P
    I -->|"frame_id + BGR frame"| P
    P -->|"frame + prompts"| D
    D -->|"boxes + labels + scores"| N
    N -->|"retained boxes"| S
    S -->|"masks + detections + model timings"| R
    R -->|"FrameResult"| M
    R -->|"detections"| V
    I -->|"original BGR frame"| V
    V -->|"annotated frame"| E
    R -->|"frame and instance records"| E
    M -->|"performance summary"| E
    E --> A
    E --> J
```