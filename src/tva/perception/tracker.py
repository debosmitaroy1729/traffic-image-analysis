"""Multi-object tracking + a per-track state machine for dedup.

Tracker wraps Ultralytics ByteTrack so every box keeps a stable track_id across
frames. TrackRegistry remembers each id's state (NEW -> CONFIRMED -> PROCESSED)
so the expensive checks run exactly ONCE per vehicle, not once per frame.
"""

from ultralytics import YOLO

from tva.common.schemas import Detection
from tva.models.detector import TRAFFIC_CLASSES


class Tracker:
    def __init__(self, model="models/weights/yolo11s.pt", conf=0.35,
                 allowed_classes=TRAFFIC_CLASSES, device=None):
        self.model = YOLO(model)
        self.conf = conf
        self.allowed_classes = allowed_classes
        self.device = device

    def update(self, frame):
        res = self.model.track(frame, persist=True, conf=self.conf,
                               tracker="bytetrack.yaml", device=self.device,
                               verbose=False)[0]
        names = res.names
        out = []
        for b in res.boxes:
            if b.id is None:           # not yet assigned a track
                continue
            name = names[int(b.cls[0])].strip()
            if self.allowed_classes and name not in self.allowed_classes:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            out.append(Detection(
                cls_id=int(b.cls[0]), cls_name=name, confidence=float(b.conf[0]),
                x1=x1, y1=y1, x2=x2, y2=y2, track_id=int(b.id[0])))
        return out


class TrackRegistry:
    NEW, CONFIRMED, PROCESSED = "NEW", "CONFIRMED", "PROCESSED"

    def __init__(self, confirm_after=3):
        self.confirm_after = confirm_after
        self.tracks = {}   # id -> {"seen": int, "state": str}

    def update(self, track_ids):
        """Bump seen-counts; promote NEW -> CONFIRMED after enough frames."""
        for tid in track_ids:
            t = self.tracks.setdefault(tid, {"seen": 0, "state": self.NEW})
            t["seen"] += 1
            if t["state"] == self.NEW and t["seen"] >= self.confirm_after:
                t["state"] = self.CONFIRMED

    def to_process(self):
        """Confirmed tracks not yet handled — these get the expensive checks."""
        return [tid for tid, t in self.tracks.items()
                if t["state"] == self.CONFIRMED]

    def mark_processed(self, tid):
        if tid in self.tracks:
            self.tracks[tid]["state"] = self.PROCESSED
