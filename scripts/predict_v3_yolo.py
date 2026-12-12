from ultralytics import YOLO
import os, zipfile

# iPhone
model = YOLO("/cluster/home/ebrahish/poles_project/version3/runs/yolo_iphone/weights/best.pt")
model.predict(
    source="/cluster/home/ebrahish/poles_project/version2/iphone_dataset/test/images",
    project="/cluster/home/ebrahish/poles_project/version3/predictions",
    name="yolo_iphone_test",
    save_txt=True, save_conf=True, imgsz=1280,
)
pred_folder = "/cluster/home/ebrahish/poles_project/version3/predictions/yolo_iphone_test/labels"
with zipfile.ZipFile("/cluster/home/ebrahish/poles_project/version3/yolo_iphone_predictions.zip", 'w') as z:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            z.write(os.path.join(pred_folder, f), f)
print("iPhone done!")

# v1
model = YOLO("/cluster/home/ebrahish/poles_project/version3/runs/yolo_v1/weights/best.pt")
model.predict(
    source="/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1/test/images",
    project="/cluster/home/ebrahish/poles_project/version3/predictions",
    name="yolo_v1_test",
    save_txt=True, save_conf=True, imgsz=1280,
)
pred_folder = "/cluster/home/ebrahish/poles_project/version3/predictions/yolo_v1_test/labels"
with zipfile.ZipFile("/cluster/home/ebrahish/poles_project/version3/yolo_v1_predictions.zip", 'w') as z:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            z.write(os.path.join(pred_folder, f), f)
print("v1 done!")
