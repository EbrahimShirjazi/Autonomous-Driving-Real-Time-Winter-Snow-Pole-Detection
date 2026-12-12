import os
import glob
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

def draw_boxes(img_path, label_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if os.path.exists(label_path):
        with open(label_path) as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = map(float, parts)
                x1 = int((cx - bw/2) * w)
                y1 = int((cy - bh/2) * h)
                x2 = int((cx + bw/2) * w)
                y2 = int((cy + bh/2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return img

# ---- Dataset 1: roadpoles_v1 ----
DS1 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1"
all_imgs_v1 = glob.glob(f"{DS1}/train/images/*")
sample_v1 = random.sample(all_imgs_v1, min(8, len(all_imgs_v1)))

fig, axes = plt.subplots(2, 4, figsize=(20, 8))
fig.suptitle("Dataset 1: roadpoles_v1 samples", fontsize=14)
for i, img_path in enumerate(sample_v1):
    label_path = img_path.replace("images", "labels").replace(".jpg", ".txt").replace(".png", ".txt").replace(".PNG", ".txt")
    img = draw_boxes(img_path, label_path)
    axes[i//4][i%4].imshow(img)
    axes[i//4][i%4].axis("off")
    axes[i//4][i%4].set_title(os.path.basename(img_path)[:15])
plt.tight_layout()
plt.savefig("samples_v1.png")
print("Saved samples_v1.png")

# ---- Dataset 2: Road_poles_iPhone ----
DS2 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/Road_poles_iPhone"
with open(f"{DS2}/Train.txt") as f:
    train_imgs = [l.strip() for l in f.readlines()]
sample_v2 = random.sample(train_imgs, min(8, len(train_imgs)))

fig, axes = plt.subplots(2, 4, figsize=(20, 8))
fig.suptitle("Dataset 2: Road_poles_iPhone samples", fontsize=14)
for i, img_path in enumerate(sample_v2):
    full_img_path = f"{DS2}/images/Train/train/{os.path.basename(img_path)}"
    filename = os.path.basename(img_path).replace(".jpg", ".txt").replace(".png", ".txt")
    full_label_path = f"{DS2}/labels/Train/train/{filename}"
    img = draw_boxes(full_img_path, full_label_path)
    axes[i//4][i%4].imshow(img)
    axes[i//4][i%4].axis("off")
    axes[i//4][i%4].set_title(os.path.basename(img_path)[:15])
plt.tight_layout()
plt.savefig("samples_v2.png")
print("Saved samples_v2.png")
