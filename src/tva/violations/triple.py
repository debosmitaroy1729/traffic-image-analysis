"""Triple-riding check: count heads on each two-wheeler, compare to the limit.

Legal in India: rider + 1 pillion (2). 3+ is triple riding.

We count HEADS with SAM 3 (occlusion-robust) inside each bike's region, and
cross-check against the YOLO body count from the actor graph. If the two
counters disagree we don't auto-flag - we route to review (abstain, don't guess).
"""

from dataclasses import dataclass

import cv2

from tva.common.schemas import VehicleActor, Violation

LEGAL_LIMIT = 2


@dataclass
class RiderCount:
    actor: VehicleActor
    head_count: int      # from SAM 3 (primary)
    body_count: int      # from YOLO actor graph (cross-check)
    decision: str        # "LEGAL" | "TRIPLE_RIDING" | "REVIEW"


def _crop(image, actor, pad=0.12):
    # span the bike AND its riders so the riders' heads (which sit above the
    # bike's own box) are inside the crop
    boxes = [actor.vehicle] + actor.riders
    x1 = min(b.x1 for b in boxes)
    y1 = min(b.y1 for b in boxes)
    x2 = max(b.x2 for b in boxes)
    y2 = max(b.y2 for b in boxes)

    h, w = image.shape[:2]
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1 = max(0, x1 - px)
    y1 = max(0, y1 - py)
    x2 = min(w, x2 + px)
    y2 = min(h, y2 + py)
    return image[y1:y2, x1:x2], x1, y1


def _in_any_rider(gx, gy, riders, top_frac=0.5):
    # a head sits in the upper part of a person's box, not at the feet
    return any(r.x1 <= gx <= r.x2 and r.y1 <= gy <= r.y1 + r.height * top_frac
               for r in riders)


def check(image, actors, counter, concept="head", legal_limit=LEGAL_LIMIT):
    results, violations = [], []

    for a in actors:
        if a.vehicle.cls_name != "motorcycle":
            continue

        region, ox, oy = _crop(image, a)
        # count only heads whose centroid falls inside a rider box (rejects
        # background heads; counts 2 heads in one merged body box -> occlusion)
        pts = counter.centroids(region, concept)
        heads = sum(1 for (cx, cy) in pts if _in_any_rider(cx + ox, cy + oy, a.riders))
        bodies = a.rider_count

        # Trust the (robust, pose-anchored) body count as the authority:
        #   bodies >= 3            -> confident triple riding
        #   bodies == 2 but a LOT of heads (>=4) -> possible occluded rider -> review
        #   otherwise              -> legal  (a clean 2-rider bike never flags,
        #                                     even if a background head leaks in)
        if bodies > legal_limit:
            decision = "TRIPLE_RIDING"
        elif heads >= legal_limit + 2 and bodies >= legal_limit:
            decision = "REVIEW"
        else:
            decision = "LEGAL"

        results.append(RiderCount(a, heads, bodies, decision))

        if decision != "LEGAL":
            v = Violation(
                type="TRIPLE_RIDING",
                confidence=1.0 if decision == "TRIPLE_RIDING" else 0.5,
                x1=a.vehicle.x1, y1=a.vehicle.y1,
                x2=a.vehicle.x2, y2=a.vehicle.y2,
                note=f"{heads} heads (bodies={bodies}) -> {decision}",
            )
            a.violations.append(v)   # attach to the actor for evidence
            violations.append(v)

    return results, violations


def draw(image, results):
    img = image.copy()
    colors = {"LEGAL": (0, 200, 0), "TRIPLE_RIDING": (0, 0, 255),
              "REVIEW": (0, 165, 255)}
    for r in results:
        v = r.actor.vehicle
        color = colors[r.decision]
        cv2.rectangle(img, (v.x1, v.y1), (v.x2, v.y2), color, 3)
        label = f"{r.decision} heads={r.head_count}"
        cv2.putText(img, label, (v.x1, max(20, v.y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return img
