"""Seed the SAM3 cache with the centroids we already paid for in the debug run.

Avoids re-charging the API just to confirm the end-to-end pipeline works.
"""

from tva.perception import actor_graph
from tva.models.detector import YOLODetector
from tva.models.sam3 import SAM3Counter
from tva.violations.triple import _crop

det = YOLODetector(conf=0.35)
image, dets = det.detect_file("data/samples/triple.jpg")
actors = actor_graph.build(dets)
a = [x for x in actors if x.vehicle.cls_name == "motorcycle"][0]
region, ox, oy = _crop(image, a)

counter = SAM3Counter()
key = counter._cache_key(region, "head")
counter._cache_put(key, [(442, 172), (555, 195), (613, 129)])
print("seeded cache key:", key)


