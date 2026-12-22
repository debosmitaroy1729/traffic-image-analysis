"""Jaywalking — a pedestrian on the carriageway away from a crossing (SEQUENCE).

A different actor from every other check: the offender is a *person*, not a
vehicle. A pedestrian whose ground-contact point sits inside the **road zone**
(carriageway polygon) but NOT inside a **crosswalk**, for a few consecutive
frames, is jaywalking. The dwell requirement avoids flagging someone who clips
the zone for a single noisy frame.

This is primarily a **safety signal** (you don't usually fine a pedestrian), so
it is flagged at a modest confidence -> REVIEW. Needs a `road_zone`; absent ->
DEFER. A `crosswalk` polygon, if present, carves out the legal crossing.
"""

from collections import defaultdict

from tva.common.geometry import point_in_poly
from tva.common.schemas import Violation


class JaywalkMonitor:
    def __init__(self, ctx, confirm=4):
        self.ctx = ctx
        self.confirm = confirm          # consecutive in-road frames required
        self.seen = defaultdict(int)
        self.flagged = set()

    def update(self, detections):
        out = []
        if not self.ctx.has_road_zone:             # no carriageway polygon -> DEFER
            return out
        for d in detections:
            tid = d.track_id
            if d.cls_name != "person" or tid is None or tid in self.flagged:
                continue
            foot = ((d.x1 + d.x2) // 2, d.y2)
            on_road = point_in_poly(foot, self.ctx.road_zone)
            on_cross = self.ctx.crosswalk and point_in_poly(foot, self.ctx.crosswalk)
            if on_road and not on_cross:
                self.seen[tid] += 1
            else:
                self.seen[tid] = 0                 # left the road / on a crossing
            if self.seen[tid] >= self.confirm:
                self.flagged.add(tid)
                out.append((Violation(
                    type="JAYWALKING", confidence=0.6,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{tid} (pedestrian) on the carriageway away from "
                         f"a crossing"),
                    tid))
        return out
