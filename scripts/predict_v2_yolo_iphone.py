from ultralytics import YOLO
import os, zipfile

model = YOLO("/cluster/home/ebrahish/poles_project/version2/runs/yolo_iphone/weights/best.pt")
model.predict(
    source="/cluster/home/ebrahish/poles_project/version2/iphone_dataset/test/images",
    project="/cluster/home/ebrahish/poles_project/version2/predictions",
    name="yolo_iphone_test",
    save_txt=True,
    save_conf=True,
    imgsz=1280,
)

pred_folder = "/cluster/home/ebrahish/poles_project/version2/predictions/yolo_iphone_test/labels"
zip_path = "/cluster/home/ebrahish/poles_project/version2/yolo_iphone_predictions.zip"
with zipfile.ZipFile(zip_path, 'w') as z:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            z.write(os.path.join(pred_folder, f), f)
print("Done!")
