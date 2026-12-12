# Real-Time Winter Snow Pole Detection for Autonomous Driving

[![Course](https://img.shields.io/badge/NTNU-TDT4265%20Computer%20Vision-0F766E)](https://github.com/EbrahimShirjazi/Autonomous-Driving-Real-Time-Winter-Snow-Pole-Detection)
[![Test Score](https://img.shields.io/badge/Official%20Test%20mAP%4050%3A95-79.04%25-2563EB)](#project-overview-at-a-glance)
[![Val mAP@50:95](https://img.shields.io/badge/Val%20mAP%4050%3A95-86.08%25-16A34A)](#domain-specialized-pipeline-best-performing-approach)
[![Val mAP@50](https://img.shields.io/badge/Val%20mAP%4050-99.33%25-16A34A)](#domain-specialized-pipeline-best-performing-approach)
[![Framework](https://img.shields.io/badge/PyTorch%20%7C%20Ultralytics-RT--DETR--L%20%26%20YOLOv8s-EE4C2C)](#training--compute-environment)

> **An AI computer vision system that detects roadside snow poles in Norwegian winter conditions to help autonomous vehicles and driver-assistance systems navigate safely when snow hides lane markings.**

---

## Project Overview (At a Glance)

### The Real-World Problem
During winter in Trøndelag, Norway, heavy snow frequently covers painted lane lines and road shoulders. To keep drivers safe, road authorities place tall, thin **snow poles** along road edges. For self-driving cars and driver-assistance cameras, spotting these narrow poles against bright snow, overcast skies, and roadside clutter is difficult—yet essential for knowing where the road ends.

### What This Project Does
I built, trained, and evaluated **12 deep-learning object detection models** on real winter road imagery to automatically locate snow poles in real time. Rather than relying on a single off-the-shelf setup, I systematically tested two modern AI vision architectures—**RT-DETR-L** (a Transformer-based detector) and **YOLOv8s** (a fast, lightweight detector)—across **4 structured engineering iterations** (`version1/`–`version4/` in this repository) on NTNU's IDUN supercomputing cluster.

### Key Results (At a Glance)
- **79.04% Official Test Score (`mAP@50:95`):** Achieved **79.04%** strict localization accuracy on the unseen test dataset using the domain-specialized **RT-DETR-L** model trained on the iPhone road dataset (`version2/runs/rtdetr_iphone`).
- **99.33% Detection Rate (`mAP@50`) & 86.08% Validation `mAP@50:95`:** Correctly detected **329 out of 330** snow poles on local validation (`98.47%` precision, `97.63%` recall) while producing **4× fewer false alarms** than the comparable YOLO baseline (`25` vs. `100` false positives).
- **Main Engineering Insight — Data Strategy Beats Model Complexity:** Splitting training data by camera source instead of pooling different camera types together improved strict localization accuracy by **+6.62 percentage points** (`79.46% → 86.08%`), outperforming longer training schedules and heavy synthetic image augmentations.
- **Accuracy vs. Speed Options:** Delivered both a high-precision Transformer model (`RT-DETR-L`) and a lightweight real-time model (`YOLOv8s`, **3.8× lower compute** at `28.6` GFLOPs) suitable for resource-constrained in-vehicle hardware.

<p align="center">
  <img src="assets/figures/01_all_experiments_benchmark.png" alt="Ranked Benchmark Across All 12 Experiments" width="98%">
</p>

> *Note on project organization & chart labels: The folder names and figure legends (`V1`–`V4` / `version1/`–`version4/`) represent internal chronological stages used to organize the experiments. Stage `V2` corresponds to the winning **camera-domain specialized training** approach.*

---

## System Pipeline

```mermaid
flowchart LR
    A["Winter Road Datasets\n(iPhone & Reference Camera Splits)"] --> B["Data Preparation & Geometry Analysis\nprepare_iphone.py | prepare_data.py | eda.py"]
    B --> C{"Training Data Strategy\n(Pooled Data vs. Camera-Specific)"}
    C --> D["NTNU IDUN GPU Cluster\nSlurm Batch Training (1280×1280 px)"]
    D --> E["RT-DETR-L (High Precision)\n32.8M params | 108.0 GFLOPs"]
    D --> F["YOLOv8s (Lightweight Edge)\n11.1M params | 28.6 GFLOPs"]
    E --> G["Validation & Error Analysis\nAccuracy, F1-Score, False Alarm Rate"]
    F --> G
    G --> H["Official Test Evaluation\n79.04% Test mAP@50:95"]
```

---

## Dataset Characteristics & Why Thin Poles Are Challenging

The project uses two winter road-scene datasets from Trøndelag, Norway (single target class: `pole`):

1. **Primary Mobile Dataset (`Road_poles_iPhone`)**
   - **Size:** `1,341` high-resolution (`1080 × 1920`) images split into `942` training (`1,169` poles), `261` validation (`330` poles), and `138` official test images.
   - **Extreme Aspect Ratio:** Snow poles are very thin vertical targets—averaging just **1.8% of image width** (~19 px wide by ~109 px tall), with a **median pixel height-to-width ratio of 5.87:1**.
   - **Scene Layout:** `1` to `3` poles per frame (mean `1.25`), concentrated along left and right roadside corridors (`y_center ≈ 0.50–0.62`).

2. **Secondary Camera Dataset (`roadpoles_v1`)**
   - **Size:** `92` validation images (`113` poles) and `46` test images hosted on the NTNU cluster.
   - **Geometry Difference:** Contains even narrower pole profiles (`~0.78%` normalized width vs. `1.80%` in the iPhone set), which is why naive dataset mixing degraded box tightness and why training at high resolution (`1280 × 1280` px) was essential.

<p align="center">
  <img src="assets/figures/05_dataset_eda_geometry.png" alt="Dataset Geometry and Spatial Heatmap" width="98%">
</p>

> **Data Privacy & Course Policy:** Per NTNU course guidelines, raw dataset images, labels, and prediction frames are excluded from this repository. All figures show aggregate statistics and evaluation metrics only.

---

## Domain-Specialized Pipeline (Best-Performing Approach)

In the first experimental stage (`version1/`), combining both datasets into a single mixed training pool caused cross-camera interference because pole widths and camera perspectives differed between sources.

In the winning camera-specialized stage (`version2/`), I trained dedicated models per camera source at `1280 × 1280` resolution with cosine learning-rate scheduling (`150` epochs for `RT-DETR-L`; `100` epochs with `dropout=0.1` and `close_mosaic=20` for `YOLOv8s`).

### Validation & Official Test Summary

| Experiment (`version2/runs/...`) | Architecture | Camera Domain | Best Epoch | Precision | Recall | F1-Score | Val mAP@50 | Val mAP@50:95 | **Official Test mAP@50:95** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rtdetr_iphone`** ⭐ | `RT-DETR-L` | `Road_poles_iPhone` | 150 / 150 | **98.47%** | 97.63% | **98.05%** | **99.33%** | **86.08%** | **79.04%** |
| **`yolo_iphone`** | `YOLOv8s` | `Road_poles_iPhone` | 88 / 100 | 96.72% | 96.06% | 96.39% | 98.13% | 77.49% | — |
| **`rtdetr_v1`** | `RT-DETR-L` | `roadpoles_v1` | 138 / 150 | 96.28% | **99.12%** | 97.68% | 99.30% | 74.14% | — |
| **`yolo_v1`** | `YOLOv8s` | `roadpoles_v1` | 55 / 85 | 84.59% | 88.50% | 86.50% | 88.08% | 49.80% | — |

### Why This Configuration Performed Best
- **Steady Convergence:** `RT-DETR-L (iPhone)` improved smoothly across all 150 epochs, reaching **86.08% validation `mAP@50:95`** (`std = 0.002` over the final 20 epochs) and generalizing to **79.04% `mAP@50:95`** on the unseen test dataset.
- **Dramatically Fewer False Alarms:** On the 261 iPhone validation images (`330` poles), `RT-DETR-L` found **329 poles** (`1` missed) with only **25 false positives** (peak F1 `0.98` at `conf = 0.77`), whereas `YOLOv8s` produced **100 false positives** (`4×` more false alarms). On `roadpoles_v1`, `RT-DETR-L` found **112 of 113 poles** with just **8 false positives** (vs. `113` for `YOLOv8s`).

<p align="center">
  <img src="assets/figures/02_v2_training_convergence.png" alt="Training Convergence Curves" width="98%">
</p>

<p align="center">
  <img src="assets/figures/03_v2_confusion_and_metrics.png" alt="Validation Precision-Recall and Confusion Matrices" width="98%">
</p>

### Unseen Test-Set Inference Behavior
Analyzing prediction distributions across the held-out test splits (`138` iPhone images and `46` `roadpoles_v1` images) confirms strong calibration without over-predicting clutter:
- **iPhone Test (`138` images):** `190` detections across `137` images (`1.39` poles/image, matching real scene density), with **87.10% mean confidence** (`93.69%` median; **87.37%** of predictions `≥ 0.75` confidence).
- **`roadpoles_v1` Test (`46` images):** `69` detections across all `46` images (`1.50` poles/image), with **82.21% mean confidence** (**85.51%** `≥ 0.75` confidence, compared to `2.91%–16.88%` for the YOLO models).

<p align="center">
  <img src="assets/figures/04_v2_test_predictions_analysis.png" alt="Test Set Prediction Confidence and Density" width="98%">
</p>

---

## Complete Experiment Matrix (All 12 Runs) & Key Engineering Lessons

| Rank | Stage | Run Name | Model | Dataset | Epochs (Logged / Target) | Best Ep | Precision | Recall | mAP@50 | **Val mAP@50:95** | Train Time |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **V2** | `rtdetr_iphone` | `RT-DETR-L` | `iPhone` | 150 / 150 | 150 | **0.9847** | 0.9763 | **0.9933** | **0.8608** | 1.99 h |
| 2 | V3 | `rtdetr_iphone` | `RT-DETR-L` | `iPhone` | 57 / 150 *(Slurm timeout)* | 50 | 0.9434 | 0.9818 | 0.9863 | 0.8377 | 0.77 h |
| 3 | V1 | `rtdetr_combined` | `RT-DETR-L` | `Combined` | 72 / 150 *(resumed)* | 69 | 0.9519 | 0.9684 | 0.9880 | 0.7946 | 7.93 h |
| 4 | V3 | `yolo_iphone` | `YOLOv8s` | `iPhone` | 150 / 150 | 148 | 0.9558 | 0.9849 | 0.9882 | 0.7946 | 0.67 h |
| 5 | V4 | `yolo_iphone2` | `YOLOv8s` | `iPhone` | 200 / 200 | 175 | 0.9576 | 0.9485 | 0.9782 | 0.7858 | 3.79 h |
| **6** | **V2** | `yolo_iphone` | `YOLOv8s` | `iPhone` | 100 / 100 | 88 | 0.9672 | 0.9606 | 0.9813 | 0.7749 | 0.66 h |
| **7** | **V2** | `rtdetr_v1` | `RT-DETR-L` | `V1` | 150 / 150 | 138 | 0.9628 | **0.9912** | **0.9930** | **0.7414** | 4.24 h |
| 8 | V1 | `yolo_combined` | `YOLOv8s` | `Combined` | 150 / 150 | 128 | 0.9461 | 0.9501 | 0.9697 | 0.7272 | 3.82 h |
| 9 | V3 | `rtdetr_v1` | `RT-DETR-L` | `V1` | 98 / 150 *(Slurm timeout)* | 96 | 0.9506 | 0.9469 | 0.9864 | 0.7069 | 0.65 h |
| 10 | V3 | `yolo_v1` | `YOLOv8s` | `V1` | 150 / 150 | 127 | 0.8432 | 0.8567 | 0.8979 | 0.5137 | 0.22 h |
| **11** | **V2** | `yolo_v1` | `YOLOv8s` | `V1` | 85 / 100 *(early stop)* | 55 | 0.8459 | 0.8850 | 0.8808 | 0.4980 | 0.13 h |
| 12 | V4 | `yolo_v12` | `YOLOv8s` | `V1` | 196 / 200 *(early stop)* | 146 | 0.6960 | 0.7700 | 0.7970 | 0.4524 | 1.32 h |

### What Worked vs. What Didn't Across All 4 Stages
1. **Stage 1 (`version1/` — Pooled Dataset):** Combining both camera domains into one dataset gave a solid starting baseline (`0.7946` mAP@50:95 for `RT-DETR-L`), but differing pole widths blurred bounding-box localization.
2. **Stage 2 (`version2/` — Domain-Specialized Training, Best Overall):** Training separate models per camera domain boosted `RT-DETR-L` by **+6.62 percentage points** (`0.8608` val / **79.04% test** `mAP@50:95`) and `YOLOv8s` by **+4.77 points** (`0.7749`).
3. **Stage 3 (`version3/` — Extended Schedules):** Extending `YOLOv8s` from 100 to 150 epochs gave a modest gain (`0.7749 → 0.7946` on iPhone), while the two `RT-DETR-L` re-runs hit cluster time limits before finishing (`epochs 57` and `98`).
4. **Stage 4 (`version4/` — Heavy Geometric & Blending Augmentations):** Adding aggressive augmentations (`mixup=0.1`, `copy_paste=0.1`, `degrees=10`, `shear=2.0`, plus test-time augmentation) hurt thin-pole localization—dropping `roadpoles_v1` `mAP@50:95` to `0.4524`—because blending and shearing distort narrow vertical edges.

<p align="center">
  <img src="assets/figures/06_ablation_and_evolution.png" alt="Ablation and Engineering Progression Across Stages" width="98%">
</p>

---

## Training & Compute Environment

- **Software Stack:** Python `3.11.5`, PyTorch `2.1.2+cu121`, Ultralytics `8.4.37`.
- **Cluster Infrastructure:** NTNU IDUN HPC (`Slurm` GPU jobs on `NVIDIA A100 40GB/80GB` and `Tesla P100 16GB`, `32 GB` RAM, `8` dataloader workers).
- **Compute Budget:** **26.18 GPU-hours** logged across all 12 experiments (**7.02 GPU-hours** for the 4 domain-specialized `version2` runs).

| Architecture | Parameters | Compute (`GFLOPs`) | Checkpoint Size | Deployment Role |
| :--- | :---: | :---: | :---: | :--- |
| **`RT-DETR-L`** | 32.81M | 108.0 | 63.39 MB | **Maximum accuracy & lowest false-positive rate** (`79.04%` test `mAP@50:95`) |
| **`YOLOv8s`** | 11.14M | 28.6 | 21.54 MB | **Lightweight real-time edge candidate** (`3.8×` fewer GFLOPs) |

---

## Repository Structure

```text
Autonomous-Driving-Real-Time-Winter-Snow-Pole-Detection/
├── README.md                                  # Project overview, benchmark results & methodology
├── experiment_comparison.csv                  # Full 12-run benchmark summary
├── assets/
│   └── figures/                               # Aggregate evaluation & EDA plots (01–06)
├── configs/
│   ├── args.yaml                              # Training hyperparameter configuration
│   ├── data.yaml                              # iPhone dataset configuration
│   ├── data_v1.yaml                           # Secondary camera dataset configuration
│   └── results.csv                            # Detailed epoch-by-epoch training log
├── notebooks/
│   └── Snow_Pole_Detection_Portfolio_Analysis_fixed.ipynb
└── scripts/
    ├── prepare_data.py                        # Stage 1 combined dataset builder
    ├── prepare_iphone.py                      # Stage 2 camera-specific dataset split builder
    ├── eda.py                                 # Bounding-box geometry & split statistics
    ├── visualize.py                           # Bounding-box visual inspection utility
    ├── plot_version2.py                       # Validation mAP curve plotter
    ├── find_best_snow_pole_version_v2.py      # Cross-experiment metrics aggregator
    ├── train_*.sh                             # NTNU IDUN Slurm training scripts
    └── predict_*.py                           # Test-set inference & submission scripts
```

---

## Reproducing the Best Pipeline

```bash
# 1. Build the camera-specific dataset split (on cluster with dataset access)
scripts/python prepare_iphone.py

# 2. Train the top-performing RT-DETR-L model (1280px, 150 epochs)
scripts/sbatch train_rtdetr_iphone.sh

# 3. Train the lightweight YOLOv8s baseline & secondary-domain models
scripts/sbatch train_yolo_iphone.sh
scripts/sbatch train_rtdetr_v1.sh
scripts/sbatch train_yolo_v1.sh

# 4. Generate test-set predictions and submission archives
scripts/python predict_v2_rtdetr_iphone.py
scripts/python predict_v2_rtdetr_v1.py
scripts/python predict_v2_yolo_iphone.py
scripts/python predict_v2_yolo_v1.py

# 5. Aggregate metrics across all 12 experiments
scripts/python find_best_snow_pole_version_v2.py
```

---

## Future Improvements
- **Embedded Hardware Optimization:** Export `RT-DETR-L` and `YOLOv8s` to FP16/INT8 TensorRT (`.engine`) or ONNX (`opset=17`) to benchmark real-time FPS on edge automotive hardware (e.g., NVIDIA Jetson Orin).
- **Teacher-Student Distillation:** Use high-confidence `RT-DETR-L` pseudo-labels (`conf ≥ 0.90`) on unlabeled winter footage to boost `YOLOv8s` precision while keeping edge-level inference speed.
- **Hard-Negative Mining:** Inspect the `25` validation false alarms to further suppress bright snow reflections and metal guardrail edges.
