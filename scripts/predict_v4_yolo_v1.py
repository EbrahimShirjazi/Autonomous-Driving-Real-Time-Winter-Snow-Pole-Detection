from ultralytics import YOLO
import os, zipfile

model = YOLO("/cluster/home/ebrahish/poles_project/version4/runs/yolo_v12/weights/best.pt")
model.predict(
    source="/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1/test/images",
    project="/cluster/home/ebrahish/poles_project/version4/predictions",
    name="yolo_v1_test",
    save_txt=True,
    save_conf=True,
    imgsz=1280,
    augment=True,
)

pred_folder = "/cluster/home/ebrahish/poles_project/version4/predictions/yolo_v1_test/labels"
zip_path = "/cluster/home/ebrahish/poles_project/version4/yolo_v1_predictions.zip"
with zipfile.ZipFile(zip_path, 'w') as z:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            z.write(os.path.join(pred_folder, f), f)
print("Done!")
