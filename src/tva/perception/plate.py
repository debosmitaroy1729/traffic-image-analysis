"""License plate detection (YOLO) + reading (VLM via OpenRouter)."""

import re

import cv2

from tva.common.schemas import PlateRead
from tva.models.detector import YOLODetector
from tva.models.vlm import VLMClient

PLATE_ROLE = (
    "You read vehicle license plates from a cropped image. "
    "Reply ONLY with JSON: "
    '{"plate": "<characters, uppercase, no spaces, empty if unreadable>", '
    '"readable": <true|false>, "confidence": <0-1>}.'
)


def _clean(text):
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


class PlateReader:
    def __init__(self, weights="models/weights/plate.pt", conf=0.35, vlm=None):
        self.detector = YOLODetector(model=weights, conf=conf, allowed_classes=None)
        self.vlm = vlm or VLMClient(role=PLATE_ROLE)

    def read(self, image):
        out = []
        for p in self.detector.detect(image):
            crop = image[p.y1:p.y2, p.x1:p.x2]
            try:
                data = self.vlm.ask_json("Read this license plate.", image=crop)
            except Exception:
                data = {}  # VLM down -> unreadable -> routes to review
            text = _clean(data.get("plate", ""))
            conf = float(data.get("confidence") or 0.0)
            if not data.get("readable", bool(text)):
                conf = 0.0
            out.append(PlateRead(box=p, text=text, conf=conf))
        return out


def draw(image, plates):
    img = image.copy()
    for pr in plates:
        b = pr.box
        cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (0, 255, 255), 2)
        label = f"{pr.text} ({pr.conf:.2f})" if pr.text else "unreadable"
        cv2.putText(img, label, (b.x1, b.y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img
