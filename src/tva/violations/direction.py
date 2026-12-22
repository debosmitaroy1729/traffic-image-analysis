"""Direction-of-travel violations: wrong-side driving and illegal U-turns.

Both hinge on a vehicle's **heading** (its motion-derived orientation) and the
**shape of its path**, read from the shared ``MotionModel`` (perception/motion.py).
A box alone can't tell a legal U-turn from sustained wrong-way driving — the
discriminators are curvature and persistence:

  - WRONG_SIDE (``DirectionMonitor``) = a SUSTAINED, roughly STRAIGHT run whose
    heading opposes the legal direction of travel. The reference direction is the
    camera's calibrated ``travel_dir`` when set, otherwise the **learned** local
    flow (FlowField consensus) — so it works on uncalibrated and two-way roads.
    A vehicle that is *turning* (high instantaneous curvature) or has only briefly
    opposed the flow is NOT flagged: that rejects legal U-turns / lane changes.

  - ILLEGAL_UTURN (``UTurnMonitor``) = a ~180 deg heading reversal (the U-turn
    arc) whose pivot falls inside a camera's ``no_uturn`` zone. Outside a defined
    no-U-turn zone a U-turn is legal, so we abstain (and only use the reversal cue
    to suppress wrong-side false positives).

Both need motion + the scene model; without them they DEFER (stay silent).
"""

from tva.common.geometry import point_in_poly
from tva.common.schemas import Violation
from tva.perception.motion import _norm

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


class DirectionMonitor:
    def __init__(self, ctx, motion, min_path=80, cos_thresh=-0.6,
                 confirm=5, turn_max=0.6):
        self.ctx = ctx
        self.motion = motion           # shared MotionModel (heading/curvature/flow)
        self.min_path = min_path       # px of travel before a decision is allowed
        self.cos_thresh = cos_thresh   # heading.ref below this == opposing flow
        self.confirm = confirm         # consecutive opposing frames required
        self.turn_max = turn_max       # rad; above == turning (not a straight run)
        self.against = {}              # track_id -> consecutive opposing count
        self.flagged = set()

    def _reference(self, tid):
        # calibrated lane vector wins; else the learned local traffic consensus
        if self.ctx.has_direction:
            return _norm(self.ctx.travel_dir)
        return self.motion.legal_dir(tid)

    def update(self, detections):
        out = []
        for d in detections:
            tid = d.track_id
            if tid is None or d.cls_name not in VEHICLES or tid in self.flagged:
                continue
            heading = self.motion.heading(tid)
            ref = self._reference(tid)
            if heading is None or ref is None:     # stationary / no reference yet
                self.against[tid] = 0
                continue

            cos = heading[0] * ref[0] + heading[1] * ref[1]
            turning = self.motion.turn_rate(tid) > self.turn_max
            if cos < self.cos_thresh and not turning:
                self.against[tid] = self.against.get(tid, 0) + 1
            else:
                self.against[tid] = 0              # turning or with-flow -> reset

            if (self.against[tid] >= self.confirm
                    and self.motion.path_length(tid) >= self.min_path):
                self.flagged.add(tid)
                # auto-issue only when the lane is calibrated; a finding off the
                # LEARNED flow is routed to REVIEW (precision into AUTO_ISSUE)
                conf = 0.85 if self.ctx.has_direction else 0.6
                ref_src = "lane direction" if self.ctx.has_direction else "traffic flow"
                out.append((Violation(
                    type="WRONG_SIDE", confidence=conf,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{tid} ({d.cls_name}) sustained travel against "
                         f"{ref_src}"),
                    tid))
        return out


class UTurnMonitor:
    """A ~180 deg heading reversal pivoting inside a no-U-turn zone."""

    def __init__(self, ctx, motion, reversal_min=2.2):
        self.ctx = ctx
        self.motion = motion
        self.reversal_min = reversal_min   # rad (~126 deg); a real U-turn -> ~pi
        self.flagged = set()

    def update(self, detections):
        out = []
        if not self.ctx.has_uturn_zone:        # no zone -> U-turns are legal here
            return out
        for d in detections:
            tid = d.track_id
            if tid is None or d.cls_name not in VEHICLES or tid in self.flagged:
                continue
            foot = ((d.x1 + d.x2) // 2, d.y2)
            if (self.motion.reversal(tid) >= self.reversal_min
                    and point_in_poly(foot, self.ctx.no_uturn)):
                self.flagged.add(tid)
                out.append((Violation(
                    type="ILLEGAL_UTURN", confidence=0.8,
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    note=f"track #{tid} ({d.cls_name}) U-turn in a no-U-turn zone"),
                    tid))
        return out
