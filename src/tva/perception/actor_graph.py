"""Link people to the vehicle they are riding (by pose, not box overlap)."""

import math

import cv2

from tva.common.schemas import VehicleActor

TWO_WHEELERS = {"motorcycle", "bicycle"}
ALL_VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}
# only these can have "riders" - you can't count car occupants from outside,
# so a pedestrian near a car must never be charged as its rider
RIDEABLE = {"motorcycle", "bicycle"}


def _contains(v, x, y, pad_up=0.20, pad=0.05):
    # riders sit on the seat -> hip may be just above the vehicle box, so we
    # pad the top more than the sides; a pedestrian behind sits outside this
    pw, ph = v.width * pad, v.height * pad
    return (v.x1 - pw <= x <= v.x2 + pw
            and v.y1 - v.height * pad_up <= y <= v.y2 + ph)


def _kpt_dist(p, k):
    # mean keypoint distance between two people, normalized by body size.
    # near-zero => same person detected twice; tightly-packed but distinct
    # riders still differ because their joints are in different places
    pairs = [(a, b) for a, b in zip(p.keypoints, k.keypoints)
             if a[2] > 0.3 and b[2] > 0.3]
    if not pairs:
        return 1e9
    d = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in pairs) / len(pairs)
    diag = math.hypot(max(p.height, k.height), max(p.width, k.width))
    return d / diag if diag else 1e9


def _dedup(persons, thresh=0.06):
    # drop duplicate detections (keep the higher-confidence one)
    kept = []
    for p in sorted(persons, key=lambda x: x.box.confidence, reverse=True):
        if all(_kpt_dist(p, k) > thresh for k in kept):
            kept.append(p)
    return kept


def build(vehicles, persons):
    """Build VehicleActors by anchoring each person's HIP to a vehicle.

    A person rides the (smallest) RIDEABLE vehicle whose seat region contains
    their hip point. Using the hip (not the whole-body box) stops a pedestrian
    behind a bike being counted; restricting to two-wheelers stops pedestrians
    near a car being counted as occupants.
    """
    actors = [VehicleActor(vehicle=v) for v in vehicles]
    rideable = [a for a in actors if a.vehicle.cls_name in RIDEABLE]

    for p in _dedup(persons):
        hx, hy = p.hip_center
        best = None
        for a in rideable:
            if _contains(a.vehicle, hx, hy):
                if best is None or a.vehicle.area < best.vehicle.area:
                    best = a  # most specific (smallest) containing vehicle
        if best is not None:
            best.riders.append(p)

    return actors


def draw(image, actors):
    img = image.copy()
    for a in actors:
        v = a.vehicle
        cv2.rectangle(img, (v.x1, v.y1), (v.x2, v.y2), (255, 100, 0), 2)
        cv2.putText(img, f"{v.cls_name}: {a.rider_count} rider(s)",
                    (v.x1, v.y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 100, 0), 2, cv2.LINE_AA)
        for r in a.riders:
            cv2.rectangle(img, (r.x1, r.y1), (r.x2, r.y2), (0, 200, 0), 2)
            # line from rider to the vehicle it's linked to
            cv2.line(img, r.center, v.center, (0, 255, 255), 2)
    return img
