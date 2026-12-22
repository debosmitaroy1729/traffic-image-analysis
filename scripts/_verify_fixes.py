"""Verify the helmet + triple logic offline (no OpenRouter reasoning)."""

import cv2

from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.perception import actor_graph
from tva.perception.actor_graph import ALL_VEHICLES, TWO_WHEELERS
from tva.violations.helmet import HelmetChecker

det = YOLODetector(conf=0.35)
pose = PoseEstimator(conf=0.35)

# 1) local helmet model catches the no-helmet rider on riders1 (hybrid local arm)
img = cv2.imread("data/samples/riders1.jpg")
_, hv = HelmetChecker().check(img)
print(f"riders1 LOCAL helmet violations: {len(hv)}  ->", [v.note for v in hv])

# 2) pose body-count per bike on triple.jpg (new triple rule keys on bodies>2)
img2 = cv2.imread("data/samples/triple.jpg")
dets = det.detect(img2)
veh = [d for d in dets if d.cls_name in ALL_VEHICLES]
ppl = pose.detect(img2)
actors = actor_graph.build(veh, ppl)
for a in actors:
    if a.vehicle.cls_name in TWO_WHEELERS:
        verdict = "TRIPLE_RIDING" if a.rider_count > 2 else "LEGAL"
        print(f"triple.jpg {a.vehicle.cls_name}: bodies={a.rider_count} -> {verdict}")
