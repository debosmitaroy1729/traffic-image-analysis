"""
Plate -> offender linking: attach each plate to the vehicle it belongs to.

Run:
    .venv\\Scripts\\python.exe scripts\\step7_link.py data\\samples\\riders1.jpg
"""

import argparse
from pathlib import Path

import cv2

from tva.perception import actor_graph
from tva.pipeline import linking
from tva.perception.actor_graph import ALL_VEHICLES
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.perception.plate import PlateReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    detector = YOLODetector(conf=args.conf)
    image, dets = detector.detect_file(args.image)
    vehicles = [d for d in dets if d.cls_name in ALL_VEHICLES]
    persons = PoseEstimator(conf=args.conf).detect(image)

    # actors for every vehicle type, so cars can own a plate too
    actors = actor_graph.build(vehicles, persons)

    plates = PlateReader(conf=args.conf).read(image)
    linking.link_plates(actors, plates)

    print(f"vehicles: {len(actors)}  plates: {len(plates)}")
    for a in actors:
        print(f"  {a}")
    unlinked = [p for p in plates if not any(x.plate is p for x in actors)]
    print(f"unlinked plates (no owning vehicle): {[p.text for p in unlinked]}")

    out = linking.draw(image, actors)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_linked.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


