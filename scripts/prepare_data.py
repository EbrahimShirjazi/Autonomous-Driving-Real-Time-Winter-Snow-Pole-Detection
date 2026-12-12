import os
import glob
import shutil
from pathlib import Path

# Output combined dataset
OUT = os.path.expanduser("~/poles_project/combined_dataset")
for split in ["train", "valid", "test"]:
    os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)

# ---- Copy Dataset 1: roadpoles_v1 ----
DS1 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1"

for split, out_split in [("train", "train"), ("valid", "valid"), ("test", "test")]:
    imgs = glob.glob(f"{DS1}/{split}/images/*")
    for img in imgs:
        shutil.copy(img, f"{OUT}/{out_split}/images/")
    labels = glob.glob(f"{DS1}/{split}/labels/*")
    for lbl in labels:
        shutil.copy(lbl, f"{OUT}/{out_split}/labels/")

print(f"DS1 copied")

# ---- Copy Dataset 2: Road_poles_iPhone ----
DS2 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/Road_poles_iPhone"

for txt_file, out_split in [("Train.txt", "train"), ("Validation.txt", "valid"), ("Test.txt", "test")]:
    with open(f"{DS2}/{txt_file}") as f:
        img_paths = [l.strip() for l in f.readlines()]
    for img_path in img_paths:
        filename = os.path.basename(img_path)
        full_img = f"{DS2}/images/Train/train/{filename}" if out_split == "train" else \
                   f"{DS2}/images/Validation/val/{filename}" if out_split == "valid" else \
                   f"{DS2}/images/Test/test/{filename}"
        if os.path.exists(full_img):
            shutil.copy(full_img, f"{OUT}/{out_split}/images/")
        txt_name = filename.replace(".jpg", ".txt").replace(".png", ".txt")
        full_lbl = f"{DS2}/labels/Train/train/{txt_name}" if out_split == "train" else \
                   f"{DS2}/labels/Validation/val/{txt_name}" if out_split == "valid" else \
                   f"{DS2}/labels/Test/test/{txt_name}"
        if os.path.exists(full_lbl):
            shutil.copy(full_lbl, f"{OUT}/{out_split}/labels/")

print(f"DS2 copied")

# ---- Count final ----
for split in ["train", "valid", "test"]:
    imgs = glob.glob(f"{OUT}/{split}/images/*")
    lbls = glob.glob(f"{OUT}/{split}/labels/*")
    print(f"{split}: {len(imgs)} images, {len(lbls)} labels")

# ---- Write data.yaml ----
yaml_content = f"""train: {OUT}/train/images
val: {OUT}/valid/images
test: {OUT}/test/images
nc: 1
names: ['pole']
"""
with open(f"{OUT}/data.yaml", "w") as f:
    f.write(yaml_content)
print("data.yaml written!")
