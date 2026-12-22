"""Stop-line / red-light detection over tracked vehicles.

Needs tracking (track ids persist across frames) + a calibrated stop line.
Two distinct violations come off the same geometry:

  - RED_LIGHT (``SignalMonitor``): a vehicle that CROSSES the stop line (signed
    side flips) while the signal is RED — it proceeded through on red.
  - STOP_LINE (``StopLineMonitor``): a vehicle that comes to REST with its
    ground-contact point already PAST the stop line while RED — it encroached and
    stopped over the line. Distinguished from red-light by stationarity, so a car
    that blows through gets RED_LIGHT while one that rolls past and halts gets
    STOP_LINE. They can co-occur and be issued together.

We flag each track at most once per violation.
"""

import math

from tva.common.schemas import Violation

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


def _side(pt, line):
    # signed side of a point vs a line (cross product); sign flip == crossing
    (x1, y1), (x2, y2) = line
    return (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1)


class SignalMonitor:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prev_side = {}      # track_id -> last signed side
        self.flagged = set()     # tracks already flagged (dedup)
        self.crossings = 0       # total stop-line crossings seen

    def update(self, detections, signal_state):
        violations = []
        if not self.ctx.calibrated:          # no stop line -> can't decide
            return violations

        for d in detections:
            if d.track_id is None or d.cls_name not in VEHICLES:
                continue                              # red-light applies to vehicles
            foot = ((d.x1 + d.x2) // 2, d.y2)        # ground-contact point
            side = _side(foot, self.ctx.stop_line)
            prev = self.prev_side.get(d.track_id)
            self.prev_side[d.track_id] = side
            if prev is None:
                continue

            crossed = (prev <= 0 < side) or (prev >= 0 > side)
            if not crossed or d.track_id in self.flagged:
                continue
            self.crossings += 1

            if signal_state == "RED":            # crossed on red -> violation
                self.flagged.add(d.track_id)
                v = Violation(
                    type="RED_LIGHT", confidence=1.0,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{d.track_id} ({d.cls_name}) crossed stop line on RED")
                violations.append((v, d.track_id))
        return violations


class StopLineMonitor:
    """Vehicle stopped with its ground-contact point PAST the stop line on RED.

    Needs the stop line AND the legal travel direction (to know which side of the
    line is 'past'). Stationarity separates this encroachment from a red-light
    run-through. Silent (DEFER) until the camera is calibrated."""

    def __init__(self, ctx, move_eps=12):
        self.ctx = ctx
        self.move_eps = move_eps       # px/frame below which a track is "still"
        self.prev = {}                 # track_id -> last centroid
        self.flagged = set()

    def _past_sign(self):
        # the sign of _side for a point nudged along travel_dir == the "past" side
        (x1, y1), (x2, y2) = self.ctx.stop_line
        tdx, tdy = self.ctx.travel_dir
        s = (x2 - x1) * tdy - (y2 - y1) * tdx
        return 1.0 if s > 0 else -1.0

    def update(self, detections, signal_state):
        violations = []
        if not (self.ctx.calibrated and self.ctx.has_direction):
            return violations               # need line + direction to decide
        if signal_state != "RED":
            return violations               # only an offence when a halt is required

        past = self._past_sign()
        for d in detections:
            if d.track_id is None or d.cls_name not in VEHICLES:
                continue
            cx, cy = d.center
            foot = ((d.x1 + d.x2) // 2, d.y2)
            prev = self.prev.get(d.track_id)
            self.prev[d.track_id] = (cx, cy)
            if prev is None or d.track_id in self.flagged:
                continue

            moved = math.hypot(cx - prev[0], cy - prev[1])
            past_line = _side(foot, self.ctx.stop_line) * past > 0
            if past_line and moved < self.move_eps:     # stopped beyond the line
                self.flagged.add(d.track_id)
                violations.append((Violation(
                    type="STOP_LINE", confidence=0.8,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{d.track_id} ({d.cls_name}) stopped beyond stop "
                         f"line on RED"),
                    d.track_id))
        return violations
