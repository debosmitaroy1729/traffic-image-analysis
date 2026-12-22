"""Over-speeding (SEQUENCE, calibrated).

Reuses the shared motion model's per-track speed: average pixels/frame over a
window, converted to km/h with the camera's pixel->metre scale and the sampling
fps. Monocular speed from a single fixed camera is an **estimate**, so a finding
is flagged at a deliberately modest confidence -> REVIEW (a human confirms);
precision into AUTO_ISSUE is reserved for the geometry-certain checks.

Needs both a `scale_mps` (metres per pixel at the measurement band) and a
`speed_limit_kmh` on the camera; absent either -> DEFER (silent).
"""

from tva.common.schemas import Violation

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


class SpeedMonitor:
    def __init__(self, ctx, motion, fps, window=10, margin_kmh=5.0, min_path=60):
        self.ctx = ctx
        self.motion = motion           # shared MotionModel (per-track path length)
        self.fps = fps or 10
        self.window = window
        self.margin_kmh = margin_kmh   # tolerance over the posted limit
        self.min_path = min_path       # px travelled before a speed is trusted
        self.flagged = set()

    def update(self, detections):
        out = []
        if not self.ctx.has_speed:                 # no scale / no limit -> DEFER
            return out
        limit = self.ctx.speed_limit_kmh
        for d in detections:
            tid = d.track_id
            if tid is None or d.cls_name not in VEHICLES or tid in self.flagged:
                continue
            path = self.motion.path_length(tid, self.window)
            if path < self.min_path:               # not enough travel to measure
                continue
            px_per_frame = path / self.window
            kmh = px_per_frame * self.ctx.scale_mps * self.fps * 3.6
            if kmh > limit + self.margin_kmh:
                self.flagged.add(tid)
                out.append((Violation(
                    type="OVERSPEED", confidence=0.65,   # monocular estimate -> REVIEW
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{tid} ({d.cls_name}) ~{kmh:.0f} km/h in a "
                         f"{limit:.0f} km/h zone"),
                    tid))
        return out
