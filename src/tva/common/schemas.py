"""Core data types passed between pipeline stages."""

from dataclasses import dataclass, field


@dataclass
class Detection:
    """A single detected object: box + class + confidence."""

    cls_id: int
    cls_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None   # set by the tracker in streaming mode

    @property
    def xyxy(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return self.width * self.height

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def __repr__(self):
        return (f"Detection({self.cls_name} {self.confidence:.2f} "
                f"@({self.x1},{self.y1})-({self.x2},{self.y2}))")


@dataclass
class Violation:
    """A detected traffic violation, tied to a region of the image."""

    type: str            # e.g. "HELMET"
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    note: str = ""

    @property
    def xyxy(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return self.width * self.height

    def __repr__(self):
        return f"Violation({self.type} {self.confidence:.2f} @{self.xyxy})"


@dataclass
class EvidenceRecord:
    """One offender's bundled, auditable evidence."""

    id: str
    camera_id: str
    timestamp: str
    vehicle: str
    plate: str
    plate_conf: float
    violations: list          # [{"type", "confidence", "note"}]
    route: str                # AUTO_ISSUE | REVIEW
    image_path: str

    def as_dict(self):
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "vehicle": self.vehicle,
            "plate": self.plate,
            "plate_conf": self.plate_conf,
            "violations": self.violations,
            "route": self.route,
            "image_path": self.image_path,
        }


@dataclass
class Person:
    """A detected person plus pose keypoints. Delegates box geometry so it can
    stand in anywhere a Detection box was used (drawing, gating, etc.)."""

    box: Detection
    keypoints: list = field(default_factory=list)  # 17 COCO (x, y, conf)

    @property
    def x1(self): return self.box.x1
    @property
    def y1(self): return self.box.y1
    @property
    def x2(self): return self.box.x2
    @property
    def y2(self): return self.box.y2
    @property
    def width(self): return self.box.width
    @property
    def height(self): return self.box.height
    @property
    def area(self): return self.box.area
    @property
    def center(self): return self.box.center
    @property
    def xyxy(self): return self.box.xyxy
    @property
    def cls_name(self): return self.box.cls_name

    def _kpt_mid(self, a, b, min_conf=0.3):
        pts = [k for k in (self.keypoints[a], self.keypoints[b]) if k[2] >= min_conf]
        if pts:
            return (int(sum(p[0] for p in pts) / len(pts)),
                    int(sum(p[1] for p in pts) / len(pts)))
        return self.box.center  # fall back to box if hips not visible

    @property
    def hip_center(self):
        # where the person sits; the key signal for "on this vehicle"
        if len(self.keypoints) >= 13:
            return self._kpt_mid(11, 12)
        return self.box.center

    def __repr__(self):
        return f"Person({self.box.confidence:.2f} @{self.box.xyxy})"


@dataclass
class PlateRead:
    """A detected license plate and the text read from it."""

    box: Detection
    text: str
    conf: float

    def __repr__(self):
        return f"PlateRead('{self.text}' {self.conf:.2f} @{self.box.xyxy})"


@dataclass
class VehicleActor:
    """A vehicle plus the people linked to it (its riders/occupants)."""

    vehicle: Detection
    riders: list = field(default_factory=list)
    plate: "PlateRead | None" = None
    violations: list = field(default_factory=list)

    @property
    def rider_count(self):
        return len(self.riders)

    def __repr__(self):
        tag = f" plate={self.plate.text}" if self.plate else ""
        return f"VehicleActor({self.vehicle.cls_name}, riders={self.rider_count}{tag})"
