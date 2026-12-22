"""Turn violating actors into auditable evidence records (image + JSON)."""

import json
from pathlib import Path

import cv2

from tva.common.schemas import EvidenceRecord

CONF_AUTO = 0.7   # violation confidence needed to consider auto-issuing
PLATE_OK = 0.5    # plate confidence needed to trust the read


def _route(actor):
    """AUTO_ISSUE only if confident AND we have a readable plate; else REVIEW."""
    conf = max((v.confidence for v in actor.violations), default=0.0)
    plate_ok = actor.plate is not None and actor.plate.text and actor.plate.conf >= PLATE_OK
    if conf >= CONF_AUTO and plate_ok:
        return "AUTO_ISSUE"
    return "REVIEW"


def _crop(image, actor, pad=0.15):
    boxes = [actor.vehicle] + actor.riders
    if actor.plate:
        boxes.append(actor.plate.box)
    x1 = min(b.x1 for b in boxes); y1 = min(b.y1 for b in boxes)
    x2 = max(b.x2 for b in boxes); y2 = max(b.y2 for b in boxes)
    h, w = image.shape[:2]
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def generate(image, actors, camera_id, timestamp, outdir="outputs/evidence"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    records = []
    offenders = [a for a in actors if a.violations]
    for i, a in enumerate(offenders, 1):
        rec_id = f"{camera_id}_{timestamp.replace(':', '').replace(' ', '_')}_{i}"
        img_path = outdir / f"{rec_id}.jpg"
        cv2.imwrite(str(img_path), _crop(image, a))

        rec = EvidenceRecord(
            id=rec_id,
            camera_id=camera_id,
            timestamp=timestamp,
            vehicle=a.vehicle.cls_name,
            plate=a.plate.text if a.plate else "",
            plate_conf=a.plate.conf if a.plate else 0.0,
            violations=[{"type": v.type, "confidence": round(v.confidence, 2),
                         "note": v.note} for v in a.violations],
            route=_route(a),
            image_path=str(img_path),
        )
        (outdir / f"{rec_id}.json").write_text(json.dumps(rec.as_dict(), indent=2))
        records.append(rec)

    return records


def crop_box(image, box, pad=0.15):
    h, w = image.shape[:2]
    px, py = int(box.width * pad), int(box.height * pad)
    return image[max(0, box.y1 - py):min(h, box.y2 + py),
                 max(0, box.x1 - px):min(w, box.x2 + px)]


def crop_candidate(image, box, side=0.25, top=1.0, bottom=0.2):
    """Crop a two-wheeler candidate, padding UPWARD generously.

    A vehicle box bounds the bike, but the rider's head/torso sit ABOVE it, so a
    tight crop would hide exactly what the worker needs to perceive. We pad ~1
    box-height up (and a little to the sides/bottom) so the riders — and the
    plate below — are all inside the crop the agent re-detects."""
    h, w = image.shape[:2]
    bw, bh = box.width, box.height
    x1 = max(0, int(box.x1 - bw * side))
    y1 = max(0, int(box.y1 - bh * top))
    x2 = min(w, int(box.x2 + bw * side))
    y2 = min(h, int(box.y2 + bh * bottom))
    return image[y1:y2, x1:x2]


def _vehicle_of(violation):
    note = violation.note
    return note.split("(")[-1].split(")")[0] if "(" in note else "vehicle"


def write_record(crop, violation, camera_id, timestamp, rec_id,
                 plate="", plate_conf=0.0, outdir="outputs/evidence"):
    """Save a ready crop + JSON for one violation (used by the stream worker)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    img_path = outdir / f"{rec_id}.jpg"
    cv2.imwrite(str(img_path), crop)

    route = ("AUTO_ISSUE" if violation.confidence >= CONF_AUTO
             and plate and plate_conf >= PLATE_OK else "REVIEW")
    rec = EvidenceRecord(
        id=rec_id, camera_id=camera_id, timestamp=timestamp,
        vehicle=_vehicle_of(violation), plate=plate, plate_conf=plate_conf,
        violations=[{"type": violation.type,
                     "confidence": round(violation.confidence, 2),
                     "note": violation.note}],
        route=route, image_path=str(img_path))
    (outdir / f"{rec_id}.json").write_text(json.dumps(rec.as_dict(), indent=2))
    return rec


def record_violation(image, box, violation, camera_id, timestamp, rec_id,
                     plate="", plate_conf=0.0, outdir="outputs/evidence"):
    """Crop from the full frame, then write (synchronous single-image path)."""
    return write_record(crop_box(image, box), violation, camera_id, timestamp,
                        rec_id, plate, plate_conf, outdir)
