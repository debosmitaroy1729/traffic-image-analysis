"""Download all model weights into models/weights/.

Run once after cloning:
"""

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

W = Path("models/weights")
W.mkdir(parents=True, exist_ok=True)

for name in ["yolo11s.pt", "yolo11s-pose.pt"]:
    target = W / name
    if target.exists():
        print(f"have {target}")
        continue
    YOLO(name)  # downloads to cwd
    if Path(name).exists():
        shutil.move(name, target)
    print(f"downloaded {target}")

hf = [
    ("sharathhhhh/safetyHelmet-detection-yolov8", "best.pt", "helmet.pt"),
    ("morsetechlab/yolov11-license-plate-detection",
     "license-plate-finetune-v1s.pt", "plate.pt"),
]
for repo, fname, out in hf:
    target = W / out
    if target.exists():
        print(f"have {target}")
        continue
    path = hf_hub_download(repo, fname)
    shutil.copy(path, target)
    print(f"downloaded {target}")

print("done.")
