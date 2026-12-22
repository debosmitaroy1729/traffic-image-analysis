import sys
import cv2
from tva.perception import actor_graph
from tva.perception.actor_graph import ALL_VEHICLES, _contains
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator

path = sys.argv[1] if len(sys.argv) > 1 else "data/samples/triple.jpg"
det = YOLODetector(conf=0.35)
image, dets = det.detect_file(path)
vehicles = [d for d in dets if d.cls_name in ALL_VEHICLES]
persons = PoseEstimator(conf=0.35).detect(image)
print("vehicles:", [(v.cls_name, v.xyxy) for v in vehicles])
print("persons:", len(persons))

vis = image.copy()
for v in vehicles:
    cv2.rectangle(vis, (v.x1, v.y1), (v.x2, v.y2), (255, 100, 0), 2)
    cv2.putText(vis, v.cls_name, (v.x1, v.y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

for p in persons:
    hx, hy = p.hip_center
    owners = [v.cls_name for v in vehicles if _contains(v, hx, hy)]
    cv2.rectangle(vis, (p.x1, p.y1), (p.x2, p.y2), (0, 255, 0), 1)
    cv2.circle(vis, (hx, hy), 6, (0, 0, 255), -1)
    cv2.putText(vis, ",".join(owners) or "-", (hx + 6, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    print(f"  person box={p.xyxy} hip=({hx},{hy}) -> {owners}")

cv2.imwrite("outputs/debug_pose.jpg", vis)
print("saved -> outputs/debug_pose.jpg")

