#!/bin/bash
#SBATCH --job-name=rtdetr_poles
#SBATCH --output=rtdetr_output_v2.log
#SBATCH --error=rtdetr_error_v2.log
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=18:00:00
#SBATCH --partition=GPUQ

module load Python/3.11.5-GCCcore-13.2.0

cd ~/poles_project

python - <<EOF
from ultralytics import RTDETR

model = RTDETR("/cluster/home/ebrahish/poles_project/runs/rtdetr_poles/weights/last.pt")

model.train(
    data="/cluster/home/ebrahish/poles_project/combined_dataset/data.yaml",
    epochs=150,
    imgsz=1280,
    batch=8,
    device=0,
    workers=8,
    name="rtdetr_poles_v2",
    project="/cluster/home/ebrahish/poles_project/runs",
    resume=True,
    cos_lr=True,
    weight_decay=0.0001,
    warmup_epochs=3,
    patience=50,
)
EOF
