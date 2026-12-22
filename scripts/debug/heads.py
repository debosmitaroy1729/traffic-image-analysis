import cv2
from tva.perception import actor_graph
from tva.models.detector import YOLODetector
from tva.models.sam3 import SAM3Counter
from tva.violations.triple import _crop, _in_any_rider

det = YOLODetector(conf=0.35)
image, dets = det.detect_file("data/samples/triple.jpg")
actors = actor_graph.build(dets)
a = [x for x in actors if x.vehicle.cls_name == "motorcycle"][0]

region, ox, oy = _crop(image, a)
print("crop size:", region.shape[1], "x", region.shape[0], "offset:", ox, oy)
print("rider boxes:", [r.xyxy for r in a.riders])

counter = SAM3Counter()
pts = counter.centroids(region, "head")
print("raw centroids (crop coords):", pts)

vis = image.copy()
for r in a.riders:
    cv2.rectangle(vis, (r.x1, r.y1), (r.x2, r.y2), (0, 200, 0), 2)
cv2.rectangle(vis, (ox, oy), (ox + region.shape[1], oy + region.shape[0]), (255, 0, 0), 2)
inb = 0
for (cx, cy) in pts:
    gx, gy = cx + ox, cy + oy
    hit = _in_any_rider(gx, gy, a.riders)
    if hit:
        inb += 1
    color = (0, 0, 255) if hit else (0, 255, 255)
    cv2.circle(vis, (gx, gy), 8, color, -1)
print(f"total heads={len(pts)}  inside rider boxes={inb}")
cv2.imwrite("outputs/debug_heads.jpg", vis)
print("saved -> outputs/debug_heads.jpg")

