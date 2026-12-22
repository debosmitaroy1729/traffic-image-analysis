"""Pyramidal tiling: in dense scenes, detect on tiles to catch small objects.

Running a detector on the whole frame misses small/distant objects. Splitting
into tiles makes each object relatively larger, so recall goes up. We merge
all detections back to full-image coords and NMS away the duplicates.
"""

from tva.common.geometry import iou

_VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}

# density is its own axis (independent of lighting): a scene with this many or
# more vehicles is "congested" and worth the extra cost of tiling. Tiling is
# deliberately NOT run on every frame - on sparse scenes it just wastes compute.
CONGEST_VEHICLES = 8


def _nms(dets, thr=0.5):
    kept = []
    for d in sorted(dets, key=lambda x: x.confidence, reverse=True):
        if all(not (k.cls_name == d.cls_name and iou(k, d) > thr) for k in kept):
            kept.append(d)
    return kept


def detect_tiled(detector, image, grid=(2, 2)):
    h, w = image.shape[:2]
    gr, gc = grid
    dets = list(detector.detect(image))  # full pass keeps big objects

    for r in range(gr):
        for c in range(gc):
            x1, x2 = c * w // gc, (c + 1) * w // gc
            y1, y2 = r * h // gr, (r + 1) * h // gr
            for d in detector.detect(image[y1:y2, x1:x2]):
                d.x1 += x1; d.x2 += x1   # shift tile coords -> global
                d.y1 += y1; d.y2 += y1
                dets.append(d)
    return _nms(dets)


def is_congested(detections, congest=CONGEST_VEHICLES):
    return sum(1 for d in detections if d.cls_name in _VEHICLES) >= congest


def detect_adaptive(detector, image, congest=CONGEST_VEHICLES, grid=(2, 2)):
    """Plain detect for normal scenes; tile only when congested.

    Returns (detections, tiled_flag). The first cheap pass also decides density,
    so we never pay for tiling on a normal (sparse) scene.
    """
    base = detector.detect(image)
    if not is_congested(base, congest):
        return base, False
    return detect_tiled(detector, image, grid), True
