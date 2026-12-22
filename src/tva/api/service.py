"""Single-image analysis for the API. Loads models once; annotates; persists
offenders to the EvidenceStore so uploads show up in the dashboard/review queue.

Local checks by default (detection, pose actor graph, helmet, plate). Plate OCR
(VLM) runs only when a plate is detected; triple-riding (SAM 3) is left to the
streaming pipeline to keep uploads fast/cheap.
"""

import base64
import time

import cv2

from tva.perception import actor_graph
from tva.perception.actor_graph import ALL_VEHICLES
from tva.pipeline import linking
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.perception.plate import PlateReader
from tva.pipeline.store import EvidenceStore
from tva.violations.helmet import HelmetChecker


class Analyzer:
    def __init__(self, conf=0.35, store=None):
        self.detector = YOLODetector(conf=conf)
        self.pose = PoseEstimator(conf=conf)
        self.helmet = HelmetChecker()
        self.plate = PlateReader(conf=conf)
        self.store = store or EvidenceStore()

    def analyze(self, image, source="upload", save=True):
        dets = self.detector.detect(image)
        vehicles = [d for d in dets if d.cls_name in ALL_VEHICLES]
        persons = self.pose.detect(image)
        actors = actor_graph.build(vehicles, persons)

        try:
            plates = self.plate.read(image)
        except Exception:
            plates = []
        linking.link_plates(actors, plates)

        _, violations = self.helmet.check(image)

        annotated = self._draw(image, dets, plates, violations)

        saved = []
        if save and violations:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            for i, v in enumerate(violations, 1):
                rec_id = f"{source}_{ts.replace(':', '').replace(' ', '_')}_{i}"
                crop = image[max(0, v.y1):v.y2, max(0, v.x1):v.x2]
                self.store.save(crop, v, source, ts, rec_id)
                saved.append(rec_id)

        ok, buf = cv2.imencode(".jpg", annotated)
        return {
            "counts": _counts(dets),
            "violations": [{"type": v.type, "confidence": round(v.confidence, 2),
                            "bbox": list(v.xyxy), "note": v.note} for v in violations],
            "plates": [{"text": p.text, "conf": round(p.conf, 2),
                        "bbox": list(p.box.xyxy)} for p in plates],
            "annotated": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
            "saved_ids": saved,
        }

    @staticmethod
    def _draw(image, dets, plates, violations):
        img = image.copy()
        for d in dets:
            color = (0, 200, 0) if d.cls_name == "person" else (0, 140, 255)
            cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, 2)
        for p in plates:
            b = p.box
            cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (0, 255, 255), 2)
            if p.text:
                cv2.putText(img, p.text, (b.x1, b.y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for v in violations:
            cv2.rectangle(img, (v.x1, v.y1), (v.x2, v.y2), (0, 0, 255), 3)
            cv2.putText(img, v.type, (v.x1, max(20, v.y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img


def _counts(dets):
    out = {}
    for d in dets:
        out[d.cls_name] = out.get(d.cls_name, 0) + 1
    return out
