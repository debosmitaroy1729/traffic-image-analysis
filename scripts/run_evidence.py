"""
Step 7 - Evidence generation: full pipeline -> per-offender evidence records.

Run:
    .venv\\Scripts\\python.exe scripts\\step8_evidence.py data\\samples\\triple.jpg --camera cam_001
"""

import argparse
import json
from datetime import datetime

from tva.perception import actor_graph
from tva.pipeline import evidence, linking
from tva.perception.actor_graph import ALL_VEHICLES
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.models.sam3 import SAM3Counter
from tva.perception.plate import PlateReader
from tva.violations import triple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--camera", default="cam_001")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--ts", default=None, help="timestamp (default: now)")
    args = parser.parse_args()
    ts = args.ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. detect + pose
    detector = YOLODetector(conf=args.conf)
    image, dets = detector.detect_file(args.image)
    vehicles = [d for d in dets if d.cls_name in ALL_VEHICLES]
    persons = PoseEstimator(conf=args.conf).detect(image)

    # 2. actor graph + plate linking
    actors = actor_graph.build(vehicles, persons)
    linking.link_plates(actors, PlateReader(conf=args.conf).read(image))

    # 3. violation checks (attach to actors)
    triple.check(image, actors, SAM3Counter())

    # 4. evidence
    records = evidence.generate(image, actors, args.camera, ts)

    print(f"offenders: {len(records)}")
    for r in records:
        print(json.dumps(r.as_dict(), indent=2))


if __name__ == "__main__":
    main()


