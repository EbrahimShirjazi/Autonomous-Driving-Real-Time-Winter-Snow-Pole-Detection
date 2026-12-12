#!/bin/bash
#SBATCH --job-name=v3_rtdetr_ip
#SBATCH --output=/cluster/home/ebrahish/poles_project/version3/rtdetr_iphone.log
#SBATCH --error=/cluster/home/ebrahish/poles_project/version3/rtdetr_iphone_error.log
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=18:00:00
#SBATCH --partition=GPUQ

module load Python/3.11.5-GCCcore-13.2.0

cd ~/poles_project

python - <<EOF
from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")
model.train(
    data="/cluster/home/ebrahish/poles_project/version2/iphone_dataset/data.yaml",
    epochs=150,
    imgsz=1280,
    batch=8,
    device=0,
    workers=8,
    name="rtdetr_iphone",
    project="/cluster/home/ebrahish/poles_project/version3/runs",
    cos_lr=True,
    weight_decay=0.0001,
    warmup_epochs=3,
    patience=50,
)
EOF
