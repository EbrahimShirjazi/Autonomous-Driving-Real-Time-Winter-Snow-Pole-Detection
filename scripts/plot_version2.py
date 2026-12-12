import os
import pandas as pd
import matplotlib.pyplot as plt

# Define paths to Version 2 result logs based on your directory structure
runs = {
    "RT-DETR (iPhone)": "version2/runs/rtdetr_iphone/results.csv",
    "YOLO (iPhone)": "version2/runs/yolo_iphone/results.csv",
    "RT-DETR (Dataset V1)": "version2/runs/rtdetr_v1/results.csv",
    "YOLO (Dataset V1)": "version2/runs/yolo_v1/results.csv",
}

plt.figure(figsize=(12, 6))

for model_name, path in runs.items():
    if os.path.exists(path):
        # Ultralytics results.csv files often have leading spaces in column names
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        
        # Check if mAP50-95 column exists
        map_col = [c for c in df.columns if 'mAP50-95' in c or 'mAP@0.5:0.95' in c]
        epoch_col = [c for c in df.columns if 'epoch' in c]
        
        if map_col and epoch_col:
            epochs = df[epoch_col[0]]
            map_vals = df[map_col[0]]
            plt.plot(epochs, map_vals, label=model_name, linewidth=2)

plt.title("Version 2 Model Benchmark: mAP@50:95 Progression", fontsize=14, fontweight='bold')
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("mAP@50:95", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# Save the chart so it can be added to GitHub
os.makedirs("portfolio_outputs", exist_ok=True)
output_path = "portfolio_outputs/version2_map_comparison.png"
plt.savefig(output_path, dpi=300)
print(f"✅ Success! Chart saved to: {output_path}")
plt.show()
