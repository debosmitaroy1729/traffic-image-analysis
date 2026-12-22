"""
Step 2 - Detection as a reusable class.

Same outcome as step 1, but now the logic lives in the `YOLODetector` class
(src/tva/models/detector.py) and returns typed `Detection` objects. The script
is just a thin command-line wrapper around the class.

Run:
    .venv\\Scripts\\python.exe scripts\\step2_detect.py data\\samples\\bus.jpg
    .venv\\Scripts\\python.exe scripts\\step2_detect.py data\\samples\\bus.jpg --model yolo11n.pt --conf 0.5
"""

import argparse
from pathlib import Path

import cv2

from tva.models.detector import YOLODetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: class-based YOLO detection.")
    parser.add_argument("image", help="path to an input image")
    parser.add_argument("--model", default="models/weights/yolo11s.pt", help="YOLO weights")
    parser.add_argument("--conf", type=float, default=0.35, help="confidence threshold")
    parser.add_argument("--outdir", default="outputs", help="output folder")
    args = parser.parse_args()

    # 1. Build the detector once (loads weights).
    detector = YOLODetector(model=args.model, conf=args.conf)

    # 2. Detect. The class hands back a clean list of Detection objects.
    image, detections = detector.detect_file(args.image)
    print(f"Found {len(detections)} traffic objects:")
    for det in detections:
        print(f"  {det}  center={det.center} area={det.area}")

    # 3. Annotate + save.
    annotated = detector.annotate(image, detections)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_step2.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()


