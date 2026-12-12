import os
import glob
import shutil

DS2 = "/cluster/projects/vc/courses/TDT17/ad/Poles2025/Road_poles_iPhone"
OUT = os.path.expanduser("~/poles_project/version2/iphone_dataset")

for split in ["train", "valid", "test"]:
    os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)

for txt_file, out_split, img_sub, lbl_sub in [
    ("Train.txt", "train", "Train/train", "Train/train"),
    ("Validation.txt", "valid", "Validation/val", "Validation/val"),
    ("Test.txt", "test", "Test/test", "Test/test"),
]:
    with open(f"{DS2}/{txt_file}") as f:
        img_paths = [l.strip() for l in f.readlines()]
    for img_path in img_paths:
        filename = os.path.basename(img_path)
        full_img = f"{DS2}/images/{img_sub}/{filename}"
        if os.path.exists(full_img):
            shutil.copy(full_img, f"{OUT}/{out_split}/images/")
        txt_name = filename.replace(".jpg", ".txt").replace(".png", ".txt")
        full_lbl = f"{DS2}/labels/{lbl_sub}/{txt_name}"
        if os.path.exists(full_lbl):
            shutil.copy(full_lbl, f"{OUT}/{out_split}/labels/")

for split in ["train", "valid", "test"]:
    imgs = glob.glob(f"{OUT}/{split}/images/*")
    lbls = glob.glob(f"{OUT}/{split}/labels/*")
    print(f"{split}: {len(imgs)} images, {len(lbls)} labels")

with open(f"{OUT}/data.yaml", "w") as f:
    f.write(f"""train: {OUT}/train/images
val: {OUT}/valid/images
test: {OUT}/test/images
nc: 1
names: ['pole']
""")
print("data.yaml written!")
