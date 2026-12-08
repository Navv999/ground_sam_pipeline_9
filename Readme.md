# Configurable Grounded-SAM Vision Pipeline

A modular vision pipeline for prompt-driven object detection and instance segmentation.

It combines:

- **Grounding DINO** for open-vocabulary object detection from text prompts.
- **Segment Anything Model (SAM)** for pixel-level instance masks using detected bounding boxes as prompts.

The pipeline supports images and recorded videos, generates annotated media, exports structured JSON, saves binary instance masks, and reports inference performance.

## Features

- Configurable target categories through YAML prompts.
- Open-vocabulary detection without retraining.
- Bounding boxes, labels, and confidence scores.
- One pixel-level segmentation mask per detected instance.
- Image and video input support.
- Multiple categories and repeated instances per frame.
- Annotated image or MP4 output.
- JSON with frame IDs, instance IDs, boxes, confidence, mask references, and processing time.
- FPS, inference latency, peak GPU memory, model, hardware, and input-resolution reporting.
- Modular architecture with separate input, inference, pipeline, visualization, metrics, and export layers.

## Architecture

```text
YAML configuration
        │
        ▼
InputSource ── image/video frames
        │
        ▼
GroundedSamInferencer
  ├── Grounding DINO: text prompt → detections
  └── SAM: detection boxes → instance masks
        │
        ▼
VisionPipeline
  ├── FrameResult
  ├── MetricsTracker
  └── visualization
        │
        ▼
OutputExporter
  ├── annotated_image.png or annotated_video.mp4
  ├── detections.json
  └── masks/*.png
```

## Project Structure

```text
CV_Pipeline/
├── main.py
├── configs/
│   └── config_1.yaml
├── src/
│   ├── __init__.py
│   ├── config_parser.py
│   ├── schemas.py
│   ├── input_source.py
│   ├── inference.py
│   ├── pipeline.py
│   ├── visualization.py
│   ├── exporter.py
│   └── metrics.py
├── Data/
├── models/
└── outputs/
```

## Setup

Create and activate a Python environment using your preferred tool, such as Conda or `venv`.

Install PyTorch and torchvision for your operating system and hardware using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The application also requires OpenCV, PyYAML, Transformers, Pillow, NumPy, and Segment Anything. 

### SAM checkpoint

1. Download the **ViT-B** checkpoint from the [official Segment Anything repository](https://github.com/facebookresearch/segment-anything).
2. Place it in the project at `models/sam_vit_b_01ec64.pth`.
3. Confirm that the YAML configuration points to the checkpoint and matching model type:

```yaml
models:
  sam_checkpoint: models/sam_vit_b_01ec64.pth
  sam_model_type: vit_b
```

If the checkpoint is stored elsewhere, update `sam_checkpoint` accordingly.

### Grounding DINO

The default `grounding_dino_model_id` is `IDEA-Research/grounding-dino-tiny`. Transformers downloads the model and processor from [Hugging Face](https://huggingface.co/IDEA-Research/grounding-dino-tiny) on the first run and caches them for later runs. The first download requires network access.

For an offline or restricted environment, obtain the complete model and processor files through an approved source, place them in a local directory, and set `grounding_dino_model_id` to that directory.

## Configuration

Example `configs/config_1.yaml`:

```yaml
input:
  path: Data/test_vid_1.mp4
  output_dir: outputs/run_01  #change this for each test run kept manual for 

prompts:
  - apple

thresholds:
  box: 0.35
  text: 0.25
  nms_iou: 0.50

models:
  grounding_dino_model_id: IDEA-Research/grounding-dino-tiny
  sam_checkpoint: models/sam_vit_b_01ec64.pth
  sam_model_type: vit_b
  device: cuda

output:
  save_annotated_media: true
  save_masks: true
  json_filename: detections.json
```

### Configurable options

| Field | Purpose |
|---|---|
| `input.path` | Input image or recorded video path |
| `input.output_dir` | Directory for all generated files |
| `prompts` | Target object categories, such as `apple`, `person`, or `forklift` |
| `thresholds.box` | Minimum Grounding DINO detection confidence |
| `thresholds.text` | Minimum text-to-object matching confidence |
| `thresholds.nms_iou` | Duplicate-box suppression threshold |
| `models.grounding_dino_model_id` | Hugging Face Grounding DINO model |
| `models.sam_checkpoint` | Local SAM checkpoint path |
| `output.save_masks` | Save one binary PNG mask per detected instance |
| `output.save_annotated_media` | Save annotated image or video |

## Running the Pipeline

Process an image:

```cmd
python main.py --config configs/config_1.yaml
```

Process a complete video:

```cmd
python main.py --config configs/config_1.yaml
```

Process only the first ten video frames:

```cmd
python main.py --config configs/config_1.yaml --max-frames 10
```

## Outputs

For an image input:

```text
outputs/run_01/
├── annotated_image.png
├── detections.json
└── masks/
    └── frame_000000_instance_000.png
```

For a video input:

```text
outputs/run_01/
├── annotated_video.mp4
├── detections.json
└── masks/
    ├── frame_000000_instance_000.png
    ├── frame_000001_instance_000.png
    └── ...
```

**Repeated runs:** When the same output directory is reused, matching JSON, annotated-media, and mask filenames are overwritten. Mask files from an earlier run may remain if the new run produces fewer detections. To keep results separate, choose a different `input.output_dir` in the configuration for each run.

## JSON Output

The pipeline exports the input resolution, performance summary, and results for each processed frame.

```json
{
  "input": {
    "resolution": {
      "width": 540,
      "height": 960
    }
  },
  "models": {
    "detector": "IDEA-Research/grounding-dino-tiny",
    "segmenter": "sam_vit_b_01ec64.pth",
    "segmenter_type": "vit_b"
  },
  "hardware": {
    "device": "cuda",
    "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU",
    "cuda_version": "12.8"
  },
  "performance": {
    "average_inference_time_ms": 822.26,
    "average_fps": 1.17,
    "peak_gpu_memory_mb": 3504.38
  },
  "frames": [
    {
      "frame_id": 0,
      "processing_time_ms": 1507.6,
      "instances": [
        {
          "instance_id": 0,
          "label": "apple",
          "confidence": 0.7925,
          "bbox_xyxy": [256.21, 379.02, 315.29, 443.62],
          "mask_reference": "masks/frame_000000_instance_000.png"
        }
      ]
    }
  ]
}
```

`bbox_xyxy` contains `[x1, y1, x2, y2]` in original frame pixels. `mask_reference` is relative to the output directory and points to a binary PNG: white pixels represent the instance and black pixels represent the background. Instance IDs are unique only within their frame. If mask saving is disabled, `mask_reference` is omitted.

## Design Decisions

- **Grounding DINO + SAM:** supports configurable text prompts and instance masks without retraining.
- **YAML configuration:** keeps prompts, thresholds, input paths, model choices, and output paths outside source code.
- **Shared schemas:** `Detection` and `FrameResult` provide a small data contract across modules.
- **Unified input iteration:** images are treated as one-frame inputs; videos are processed frame-by-frame through the same pipeline.
- **Mask PNG references:** binary masks are stored as separate files rather than large raw arrays inside JSON.
- **Separate exporter:** inference does not perform file I/O, keeping model logic independent from outputs.
- **Per-frame instance IDs:** simple and sufficient for detection/segmentation output; object tracking is intentionally outside the current scope.

## Limitations

- Grounding DINO + SAM is more flexible than fixed-class detectors, but it is slower.
- Performance depends heavily on prompt quality, confidence thresholds, input resolution, and GPU hardware.
- Instance IDs are reset for every frame; this pipeline does not provide persistent object tracking.
- Prompt-based detection may miss objects or generate false positives for ambiguous prompts.
- GPU memory reports PyTorch-managed CUDA memory rather than total system-wide GPU memory.
- The current implementation uses PyTorch CUDA inference; TensorRT optimization is a future improvement.

## Future Optimizations

- Export compatible model components to ONNX/TensorRT where practical.
- Use FP16 inference.
- Run detection less frequently and propagate masks between video frames.
- Add object tracking for persistent IDs.
- Batch frames where GPU memory allows.
- Use a larger Grounding DINO model when accuracy is more important than speed.
