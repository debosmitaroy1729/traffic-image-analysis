"""
Step 4 - Build the actor graph (link riders to their vehicle).

Run:
    .venv\\Scripts\\python.exe scripts\\step4_actors.py data\\samples\\riders1.jpg
"""

import argparse
from pathlib import Path

import cv2

from tva.perception import actor_graph
from tva.perception.actor_graph import TWO_WHEELERS
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/weights/yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    detector = YOLODetector(model=args.model, conf=args.conf)
    image, dets = detector.detect_file(args.image)
    vehicles = [d for d in dets if d.cls_name in TWO_WHEELERS]
    persons = PoseEstimator(conf=args.conf).detect(image)

    actors = actor_graph.build(vehicles, persons)
    print(f"detections: {len(dets)}  ->  vehicles with riders: {len(actors)}")
    for a in actors:
        print(f"  {a}")
        for r in a.riders:
            print(f"      rider: {r}")

    out = actor_graph.draw(image, actors)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_actors.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


