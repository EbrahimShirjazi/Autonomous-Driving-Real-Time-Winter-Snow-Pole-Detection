from ultralytics import RTDETR
import os, zipfile

model = RTDETR("/cluster/home/ebrahish/poles_project/version2/runs/rtdetr_v1/weights/best.pt")
model.predict(
    source="/cluster/projects/vc/courses/TDT17/ad/Poles2025/roadpoles_v1/test/images",
    project="/cluster/home/ebrahish/poles_project/version2/predictions",
    name="rtdetr_v1_test",
    save_txt=True,
    save_conf=True,
    imgsz=1280,
)

pred_folder = "/cluster/home/ebrahish/poles_project/version2/predictions/rtdetr_v1_test/labels"
zip_path = "/cluster/home/ebrahish/poles_project/version2/rtdetr_v1_predictions.zip"
with zipfile.ZipFile(zip_path, 'w') as z:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            z.write(os.path.join(pred_folder, f), f)
print("Done!")
