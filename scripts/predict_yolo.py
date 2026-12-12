import os
import zipfile

pred_folder = "/cluster/home/ebrahish/poles_project/predictions/yolo_test/labels"

iphone_zip = "/cluster/home/ebrahish/poles_project/yolo_iphone_predictions.zip"
v1_zip = "/cluster/home/ebrahish/poles_project/yolo_v1_predictions.zip"

with zipfile.ZipFile(iphone_zip, 'w') as z1, zipfile.ZipFile(v1_zip, 'w') as z2:
    for f in os.listdir(pred_folder):
        if f.endswith('.txt'):
            full_path = os.path.join(pred_folder, f)
            if f.startswith('frame'):
                z2.write(full_path, f)
            else:
                z1.write(full_path, f)

print("Done! Two zips created.")
