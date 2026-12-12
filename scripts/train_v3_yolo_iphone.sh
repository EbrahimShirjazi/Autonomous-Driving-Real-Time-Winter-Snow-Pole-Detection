#!/bin/bash
#SBATCH --job-name=v3_yolo_ip
#SBATCH --output=/cluster/home/ebrahish/poles_project/version3/yolo_iphone.log
#SBATCH --error=/cluster/home/ebrahish/poles_project/version3/yolo_iphone_error.log
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --partition=GPUQ

module load Python/3.11.5-GCCcore-13.2.0

cd ~/poles_project

python - <<EOF
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data="/cluster/home/ebrahish/poles_project/version2/iphone_dataset/data.yaml",
    epochs=150,
    imgsz=1280,
    batch=8,
    device=0,
    workers=8,
    name="yolo_iphone",
    project="/cluster/home/ebrahish/poles_project/version3/runs",
    augment=True,
    mosaic=1.0,
    flipud=0.3,
    degrees=5.0,
    hsv_v=0.4,
    hsv_s=0.7,
    scale=0.5,
    translate=0.1,
    erasing=0.4,
    patience=50,
    cos_lr=True,
    weight_decay=0.0005,
    warmup_epochs=3,
)
EOF
