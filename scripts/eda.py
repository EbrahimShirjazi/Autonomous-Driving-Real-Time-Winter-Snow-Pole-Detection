import os
import glob
import numpy as np
import matplotlib.pyplot as plt

# ---- Dataset 1: roadpoles_v1 ----
DS1 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1"

ds1_stats = {}
for split in ["train", "valid", "test"]:
    imgs = glob.glob(f"{DS1}/{split}/images/*")
    labels = glob.glob(f"{DS1}/{split}/labels/*")
    ds1_stats[split] = (len(imgs), len(labels))

box_widths_v1, box_heights_v1, boxes_per_image_v1 = [], [], []
for label_file in glob.glob(f"{DS1}/train/labels/*.txt"):
    with open(label_file) as f:
        lines = [l for l in f.readlines() if l.strip()]
    boxes_per_image_v1.append(len(lines))
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            _, x, y, w, h = map(float, parts)
            box_widths_v1.append(w)
            box_heights_v1.append(h)

# ---- Dataset 2: Road_poles_iPhone ----
DS2 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/Road_poles_iPhone"

with open(f"{DS2}/Train.txt") as f:
    train_imgs = f.readlines()
with open(f"{DS2}/Validation.txt") as f:
    val_imgs = f.readlines()
with open(f"{DS2}/Test.txt") as f:
    test_imgs = f.readlines()

box_widths_v2, box_heights_v2, boxes_per_image_v2 = [], [], []
for img_path in train_imgs:
    img_path = img_path.strip()
    filename = os.path.basename(img_path).replace(".jpg", ".txt").replace(".png", ".txt")
    full_label_path = f"{DS2}/labels/Train/train/{filename}"
    if os.path.exists(full_label_path):
        with open(full_label_path) as f:
            lines = [l for l in f.readlines() if l.strip()]
        boxes_per_image_v2.append(len(lines))
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                _, x, y, w, h = map(float, parts)
                box_widths_v2.append(w)
                box_heights_v2.append(h)

# ---- Print Summary ----
print("=" * 50)
print("DATASET 1: roadpoles_v1")
print("=" * 50)
for split, (imgs, labels) in ds1_stats.items():
    print(f"  {split}: {imgs} images, {labels} labels")
print(f"  Avg boxes/image: {np.mean(boxes_per_image_v1):.2f}")
print(f"  Avg box width:   {np.mean(box_widths_v1):.4f}")
print(f"  Avg box height:  {np.mean(box_heights_v1):.4f}")
print(f"  Min/Max boxes:   {min(boxes_per_image_v1)}, {max(boxes_per_image_v1)}")

print()
print("=" * 50)
print("DATASET 2: Road_poles_iPhone")
print("=" * 50)
print(f"  train: {len(train_imgs)} images")
print(f"  valid: {len(val_imgs)} images")
print(f"  test:  {len(test_imgs)} images")
if boxes_per_image_v2:
    print(f"  Avg boxes/image: {np.mean(boxes_per_image_v2):.2f}")
    print(f"  Avg box width:   {np.mean(box_widths_v2):.4f}")
    print(f"  Avg box height:  {np.mean(box_heights_v2):.4f}")
    print(f"  Min/Max boxes:   {min(boxes_per_image_v2)}, {max(boxes_per_image_v2)}")
else:
    print("  No labels found — check label paths")

# ---- Plot ----
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("EDA: Snow Pole Datasets", fontsize=14)

axes[0][0].hist(box_widths_v1, bins=30, color='blue', alpha=0.7)
axes[0][0].set_title("V1 - Box Widths")
axes[0][1].hist(box_heights_v1, bins=30, color='green', alpha=0.7)
axes[0][1].set_title("V1 - Box Heights")
axes[0][2].hist(boxes_per_image_v1, bins=20, color='red', alpha=0.7)
axes[0][2].set_title("V1 - Boxes per Image")

if box_widths_v2:
    axes[1][0].hist(box_widths_v2, bins=30, color='blue', alpha=0.7)
    axes[1][0].set_title("iPhone - Box Widths")
    axes[1][1].hist(box_heights_v2, bins=30, color='green', alpha=0.7)
    axes[1][1].set_title("iPhone - Box Heights")
    axes[1][2].hist(boxes_per_image_v2, bins=20, color='red', alpha=0.7)
    axes[1][2].set_title("iPhone - Boxes per Image")

plt.tight_layout()
plt.savefig("eda_combined.png")
print("\nPlot saved to eda_combined.png")
