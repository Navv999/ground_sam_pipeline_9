Pipeline Performance Evaluation

1. Model Configuration

Parameter| Configuration
Object Detector| Grounding DINO Tiny
Instance Segmentation| SAM ViT-B
Framework| PyTorch
Approach| Zero-shot detection and segmentation
Post-processing| Standard Grounding DINO
Additional Training| None

2. Evaluation Overview

Dataset| Images| Categories| Evaluation API
COCO 2017| 500| 3| COCOeval
YCB-Video| 500| 21| COCOeval
LVIS v1.0| 500| 9| LVISEval

3. Evaluation Criteria

Predicted bounding boxes and segmentation masks are mapped to dataset category IDs and compared against ground-truth annotations using the respective evaluation APIs.

Predictions are ranked by confidence scores, and Average Precision (AP) is calculated using interpolated precision across 101 recall thresholds.

- mAP (0.50:0.95): Mean AP across evaluated categories and ten IoU thresholds from 0.50 to 0.95, in increments of 0.05.
- AP50: Average Precision at 0.50 IoU.
- AP75: Average Precision at 0.75 IoU.
- AR: Average Recall across evaluated IoU thresholds.

Detection and segmentation scores are calculated independently using bounding box and mask IoU, respectively.

4. COCO 2017 Evaluation

Script: "evaluate_coco.py"

Images: 500

Categories: Person, Car, Dog

Metric| Detection| Segmentation
mAP (0.50:0.95)| 54.5%| 43.7%
AP50| 65.3%| 63.3%
AP75| 60.1%| 52.9%
AP Small| 31.6%| 23.5%
AP Medium| 47.9%| 36.1%
AP Large| 73.7%| 61.0%
AR@100| 59.8%| 50.4%

Execution:

python evaluate_coco.py

5. YCB-Video Evaluation

Script: "evaluate_ycb.py"

Images: 500

Categories: 21 YCB object categories

BOP-format annotations and visible segmentation masks are converted into COCO-compatible format for 2D detection and segmentation evaluation.

Metric| Detection| Segmentation
mAP (0.50:0.95)| 14.8%| 11.9%
AP50| 17.0%| 16.9%
AP75| 17.0%| 14.7%
AP Small| 0.0%| 0.0%
AP Medium| 23.1%| 20.9%
AP Large| 16.7%| 14.2%
AR@100| 17.7%| 14.3%

Execution:

python evaluate_ycb.py

6. LVIS v1.0 Evaluation

Script: "evaluate_lvis.py"

Images: 500

Categories: Backpack, Banana, Bicycle, Bottle, Cat, Chair, Dog, Person and Umbrella.

Evaluation is performed using LVIS validation annotations and locally available COCO images through the native LVIS evaluation API.

Metric| Detection| Segmentation
mAP (0.50:0.95)| 46.9%| 39.3%
AP50| 53.7%| 53.1%
AP75| 51.1%| 41.7%
AP Small| 23.0%| 17.4%
AP Medium| 38.7%| 29.1%
AP Large| 70.2%| 63.4%
AR@300| 49.8%| 42.4%

Evaluated bounding boxes: 1,526

Evaluated segmentation masks: 1,526

Execution:

python evaluate_lvis.py

7. Overall Performance Summary

Dataset| Images| Detection mAP| Segmentation mAP
COCO 2017| 500| 54.5%| 43.7%
YCB-Video| 500| 14.8%| 11.9%
LVIS v1.0| 500| 46.9%| 39.3%

8. Runtime Performance

Parameter| Measurement
GPU| 
CPU| 
RAM| 
CUDA Version| 
Input Resolution| 
Average Inference Time (ms)| 
Processing FPS| 
Peak GPU Memory (MiB)| 

9. Observations and Limitations

- The pipeline demonstrates zero-shot detection and segmentation across three dataset subsets without model fine-tuning.
- COCO and LVIS evaluations show better performance on larger objects.
- Lower YCB accuracy is associated in part with ambiguous and incomplete labels generated for specialized object categories.
- Predictions with unmatched category labels are excluded from evaluation.
- Results represent selected dataset subsets and categories, rather than complete official benchmarks.
- LVIS evaluation covers selected frequent categories.
- YCB evaluation measures 2D detection and segmentation, not 6D pose estimation.

10. Experimental Optimization

An alternative prompt-level scoring mechanism was investigated to address ambiguous label extraction during YCB evaluation.

Metric| Initial Baseline| Experimental
Detection mAP| 16.3%| 39.9%
Segmentation mAP| 13.2%| 26.1%

Both results were obtained on the same preliminary 20-image YCB subset without model retraining.

The experimental approach remains separate from the submitted implementation and requires further validation on larger datasets.
