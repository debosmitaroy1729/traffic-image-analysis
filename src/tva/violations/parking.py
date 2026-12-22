"""Illegal / obstructive parking (GEOMETRY + SEQUENCE).

A vehicle is parked illegally when it is STATIONARY inside a no-parking ZONE for
long enough to rule out a brief halt in traffic. Both conditions need real
signal the pixels don't carry:

  - GEOMETRY: the no-parking polygon from the camera scene model. Without it we
    DEFER (the monitor stays silent).
  - SEQUENCE: stationarity confirmed over time — the vehicle's centroid barely
    moves for `dwell_frames` consecutive frames while its footprint sits in the
    zone. A vehicle merely queued in traffic moves on and never accrues the dwell.

Flagged once per track when the dwell threshold is crossed.
"""

import math

from tva.common.geometry import point_in_poly
from tva.common.schemas import Violation

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


class ParkingMonitor:
    def __init__(self, ctx, move_eps=12, dwell_frames=15):
        self.ctx = ctx
        self.move_eps = move_eps          # px/frame below which a track is "still"
        self.dwell_frames = dwell_frames  # consecutive still-in-zone frames == parked
        self.prev = {}                    # track_id -> last centroid
        self.dwell = {}                   # track_id -> consecutive still-in-zone count
        self.flagged = set()

    def update(self, detections):
        violations = []
        if not self.ctx.has_parking_zone:        # no zone defined -> can't decide
            return violations

        for d in detections:
            if d.track_id is None or d.cls_name not in VEHICLES:
                continue
            cx, cy = d.center
            foot = ((d.x1 + d.x2) // 2, d.y2)    # ground-contact point
            prev = self.prev.get(d.track_id)
            self.prev[d.track_id] = (cx, cy)
            if prev is None or d.track_id in self.flagged:
                continue

            moved = math.hypot(cx - prev[0], cy - prev[1])
            in_zone = point_in_poly(foot, self.ctx.no_parking)
            if in_zone and moved < self.move_eps:
                self.dwell[d.track_id] = self.dwell.get(d.track_id, 0) + 1
            else:
                self.dwell[d.track_id] = 0       # moved or left zone -> reset

            if self.dwell.get(d.track_id, 0) >= self.dwell_frames:
                self.flagged.add(d.track_id)
                violations.append((Violation(
                    type="ILLEGAL_PARKING", confidence=0.9,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{d.track_id} ({d.cls_name}) stationary in "
                         f"no-parking zone"),
                    d.track_id))
        return violations
