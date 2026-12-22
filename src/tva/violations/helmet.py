"""Helmet violation check.

Two backends:
  - HelmetChecker: a pre-trained with/without-helmet YOLO model (fast, local, but
    out-of-distribution-fragile on unusual scenes).
  - check_helmet_vlm: per-rider VLM check (robust/generalises; one call per rider).
    Uses the pose actor graph to find riders, crops each head, asks the VLM.
"""

import cv2

from tva.common.schemas import Violation
from tva.models.detector import YOLODetector
from tva.perception.actor_graph import TWO_WHEELERS

NO_HELMET_COLOR = (0, 0, 255)   # red
HELMET_COLOR = (0, 200, 0)      # green

HELMET_ROLE = (
    "You check motorcycle helmet compliance from a cropped image of a rider's "
    "head and upper body. Reply ONLY JSON: {\"helmet\": true|false}. helmet=true "
    "ONLY if a hard protective helmet is worn; a bare head, cap, hat, turban or "
    "hood is NOT a helmet."
)


def check_helmet_vlm(image, actors, vlm):
    """For each rider on a two-wheeler, ask the VLM if they wear a helmet."""
    h, w = image.shape[:2]
    violations = []
    for a in actors:
        if a.vehicle.cls_name not in TWO_WHEELERS:
            continue
        for r in a.riders:
            hy2 = r.y1 + int(r.height * 0.45)          # head/upper-body region
            crop = image[max(0, r.y1):min(h, hy2), max(0, r.x1):min(w, r.x2)]
            if crop.size == 0:
                continue
            try:
                ans = vlm.ask_json("Is this rider wearing a helmet?", image=crop)
            except Exception:
                continue                                # VLM down -> skip (abstain)
            if ans.get("helmet") is False:
                violations.append(Violation(
                    type="HELMET", confidence=0.9,
                    x1=r.x1, y1=r.y1, x2=r.x2, y2=hy2,
                    note="rider without helmet"))
    return violations


def check_helmet(image, actors, helmet_model, vlm):
    """Hybrid: local model (in-distribution recall) UNION VLM per rider (OOD
    recall), deduped. Catches both clean scenes and unusual ones."""
    from tva.common.geometry import io_min

    _, local = helmet_model.check(image)
    out = list(local)
    for vv in check_helmet_vlm(image, actors, vlm):
        if all(io_min(vv, lv) < 0.3 for lv in local):   # not already found locally
            out.append(vv)
    return out


class HelmetChecker:
    def __init__(self, weights="models/weights/helmet.pt", conf=0.35):
        # this model has its own classes ("With helmet"/"Without helmet"),
        # so don't apply the traffic-class filter
        self.detector = YOLODetector(model=weights, conf=conf, allowed_classes=None)

    def check(self, image):
        dets = self.detector.detect(image)
        violations = []
        for d in dets:
            if d.cls_name.lower() == "without helmet":
                violations.append(Violation(
                    type="HELMET",
                    confidence=d.confidence,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note="rider without helmet",
                ))
        return dets, violations


def draw(image, dets, violations):
    img = image.copy()

    # heads: green if helmet, red if not
    for d in dets:
        color = NO_HELMET_COLOR if d.cls_name.lower() == "without helmet" else HELMET_COLOR
        cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, 2)
        cv2.putText(img, d.cls_name, (d.x1, d.y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # banner with the violation count
    if violations:
        msg = f"{len(violations)} HELMET VIOLATION(S)"
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), NO_HELMET_COLOR, -1)
        cv2.putText(img, msg, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img
