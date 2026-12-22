"""Wrapper around Ultralytics YOLO so the rest of the code stays model-agnostic."""

import cv2
from ultralytics import YOLO

from tva.common.schemas import Detection

TRAFFIC_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

PERSON_COLOR = (0, 200, 0)
VEHICLE_COLOR = (0, 140, 255)


class YOLODetector:
    def __init__(self, model="models/weights/yolo11s.pt", conf=0.35, iou=0.45, allowed_classes=TRAFFIC_CLASSES, device=None):
        self.model = YOLO(model)
        self.conf = conf
        self.iou = iou
        self.allowed_classes = allowed_classes
        self.device = device

    def detect(self, image):
        res = self.model(image, conf=self.conf, iou=self.iou, device=self.device, verbose=False)[0]
        names = res.names

        out = []
        for b in res.boxes:
            name = names[int(b.cls[0])].strip()
            if self.allowed_classes and name not in self.allowed_classes:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            out.append(Detection(
                cls_id=int(b.cls[0]),
                cls_name=name,
                confidence=float(b.conf[0]),
                x1=x1, y1=y1, x2=x2, y2=y2,
            ))
        return out

    def __call__(self, image):
        return self.detect(image)

    def detect_file(self, path):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"couldn't read image: {path}")
        return image, self.detect(image)

    @staticmethod
    def annotate(image, detections, copy=True):
        img = image.copy() if copy else image
        for d in detections:
            color = PERSON_COLOR if d.cls_name == "person" else VEHICLE_COLOR
            cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, 2)

            label = f"{d.cls_name} {d.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            # filled background behind the text so it's readable on any image
            cv2.rectangle(img, (d.x1, d.y1 - th - 6), (d.x1 + tw, d.y1), color, -1)
            cv2.putText(img, label, (d.x1, d.y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return img
