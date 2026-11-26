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

Create and activate a Python environment, then install PyTorch with CUDA support appropriate for your GPU.

Install application dependencies:

```cmd
pip install opencv-python PyYAML transformers accelerate pillow safetensors
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Download the SAM ViT-B checkpoint:

```cmd
if not exist models mkdir models
curl.exe -L "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" -o "models\sam_vit_b_01ec64.pth"
```

Grounding DINO is loaded through Hugging Face Transformers. The model is downloaded automatically on the first run and then cached locally.

## Configuration

Example `configs/config_1.yaml`:

```yaml
input:
  path: Data/test_vid_1.mp4
  output_dir: outputs/run_01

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

## JSON Output

Each result includes input metadata, selected models, hardware information, performance metrics, per-frame processing time, and detected instances.

```json
{
  "input": {
    "path": "Data/test_vid_1.mp4",
    "type": "video",
    "resolution": {
      "width": 540,
      "height": 960
    },
    "source_fps": 25.0
  },
  "models": {
    "detector": "IDEA-Research/grounding-dino-tiny",
    "segmenter": "sam_vit_b_01ec64.pth"
  },
  "hardware": {
    "device": "cuda",
    "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU",
    "cuda_version": "12.8"
  },
  "performance": {
    "frames_processed": 10,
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

`mask_reference` points to a binary PNG image where white pixels represent the detected instance and black pixels represent the background.

## Design Decisions

- **Grounding DINO + SAM:** supports configurable text prompts and instance masks without retraining.
- **YAML configuration:** keeps prompts, thresholds, input paths, model choices, and output paths outside source code.
- **Shared schemas:** `Detection` and `FrameResult` provide a small data contract across modules.
- **Unified input iteration:** images are treated as one-frame inputs; videos are processed frame-by-frame through the same pipeline.
- **Mask PNG references:** binary masks are stored as separate files rather than large raw arrays inside JSON.
- **Separate exporter:** inference does not perform file I/O, keeping model logic independent from outputs.
- **Per-frame instance IDs:** simple and sufficient for detection/segmentation output; object tracking is intentionally outside the current scope.

## Performance Result

Tested on:

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- CUDA: 12.8
- Detector: `IDEA-Research/grounding-dino-tiny`
- Segmenter: SAM ViT-B
- Input: `540 × 960` video
- Average inference time: approximately `822 ms/frame`
- Average throughput: approximately `1.17 FPS`
- Peak PyTorch GPU memory: approximately `3504 MB`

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