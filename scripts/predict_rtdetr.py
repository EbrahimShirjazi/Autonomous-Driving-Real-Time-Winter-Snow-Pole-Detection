from ultralytics import RTDETR
import os
import zipfile

model = RTDETR("/cluster/home/ebrahish/poles_project/runs/rtdetr_poles/weights/best.pt")

model.predict(
    source="/cluster/home/ebrahish/poles_project/combined_dataset/test/images",
    project="/cluster/home/ebrahish/poles_project/predictions",
    name="rtdetr_test",
    save_txt=True,
    save_conf=True,
    imgsz=1280,
)

pred_folder = "/cluster/home/ebrahish/poles_project/predictions/rtdetr_test/labels"

iphone_zip = "/cluster/home/ebrahish/poles_project/rtdetr_iphone_predictions.zip"
v1_zip = "/cluster/home/ebrahish/poles_project/rtdetr_v1_predictions.zip"

with zipfile.ZipFile(iphone_zip, 'w') as z1, zipfile.ZipFile(v1_zip, 'w') as z2:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            full_path = os.path.join(pred_folder, f)
            if f.startswith('frame'):
                z2.write(full_path, f)
            else:
                z1.write(full_path, f)

print("Done! RT-DETR predictions zipped.")
