"""
Step 5 - Triple-riding detection (YOLO actor graph + SAM 3 head counting).

Run (needs sam3.pt weights downloaded):
    .venv\\Scripts\\python.exe scripts\\step5_triple.py data\\samples\\triple.jpg
"""

import argparse
from pathlib import Path

import cv2

from tva.perception import actor_graph
from tva.perception.actor_graph import TWO_WHEELERS
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.models.sam3 import SAM3Counter
from tva.violations import triple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/weights/yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--concept", default="head")
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    detector = YOLODetector(model=args.model, conf=args.conf)
    image, dets = detector.detect_file(args.image)
    vehicles = [d for d in dets if d.cls_name in TWO_WHEELERS]
    persons = PoseEstimator(conf=args.conf).detect(image)

    actors = actor_graph.build(vehicles, persons)
    print(f"two-wheelers found: {sum(1 for a in actors if a.vehicle.cls_name == 'motorcycle')}")

    counter = SAM3Counter()
    results, violations = triple.check(image, actors, counter, concept=args.concept)

    for r in results:
        print(f"  {r.actor.vehicle.cls_name}: heads={r.head_count} "
              f"bodies={r.body_count} -> {r.decision}")
    print(f"violations: {len(violations)}")

    out = triple.draw(image, results)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_triple.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


