"""Per-track motion + a learned spatial flow field.

Direction-based violations (wrong-side, U-turn) can't be decided from a vehicle's
*box* — they need its **heading** (which way it's actually pointing/going) and the
**shape of its path** (a U-turn arc looks nothing like a straight wrong-way run).
This module is the shared motion authority the producer's direction monitors read
from, so each track's trajectory is maintained ONCE per frame, not per monitor.

Two pieces:

  - ``TrackTrajectory`` — a short ring buffer of a track's centroids, exposing
    heading (smoothed over a window), instantaneous speed, path length, net
    displacement, the *turn rate* (how sharply it's curving right now) and the
    *reversal* (how far the early vs late heading have flipped — the U-turn cue).

  - ``FlowField`` — a coarse grid that LEARNS the dominant direction of travel in
    each region from traffic consensus (a speed-weighted EMA of headings). Most
    vehicles obey the lane, so the modal local direction *is* the legal one — which
    means wrong-way works on an **uncalibrated** camera, and (because it's
    per-cell) on **two-way roads** where a single global vector would cancel out.

``MotionModel`` ties them together and is updated once per frame by the pipeline.
"""

import math
from collections import defaultdict, deque


def _norm(v):
    m = math.hypot(v[0], v[1])
    return (v[0] / m, v[1] / m) if m > 1e-9 else (0.0, 0.0)


def _angle(a, b):
    """Unsigned angle (radians, 0..pi) between two vectors."""
    da, db = _norm(a), _norm(b)
    dot = max(-1.0, min(1.0, da[0] * db[0] + da[1] * db[1]))
    return math.acos(dot)


class TrackTrajectory:
    def __init__(self, maxlen=30, move_eps=1.0):
        self.pts = deque(maxlen=maxlen)
        self.move_eps = move_eps        # px; below this a step counts as "still"

    def add(self, cx, cy):
        self.pts.append((cx, cy))

    def __len__(self):
        return len(self.pts)

    def speed(self):
        if len(self.pts) < 2:
            return 0.0
        a, b = self.pts[-2], self.pts[-1]
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def heading(self, window=6):
        """Smoothed travel direction over the last `window` steps, or None if the
        track is (near-)stationary — a stopped vehicle has no motion heading."""
        n = len(self.pts)
        if n < 2:
            return None
        k = min(window, n - 1)
        a, b = self.pts[-1 - k], self.pts[-1]
        v = (b[0] - a[0], b[1] - a[1])
        return _norm(v) if math.hypot(v[0], v[1]) > self.move_eps else None

    def path_length(self, window=12):
        pts = list(self.pts)[-window - 1:]
        return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                   for i in range(len(pts) - 1))

    def net_disp(self, window=12):
        pts = list(self.pts)[-window - 1:]
        if len(pts) < 2:
            return 0.0
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])

    def turn_rate(self, window=4):
        """Instantaneous curvature: angle between the last two short segments.
        High while a vehicle is turning (so we don't read a turn as wrong-way)."""
        pts = list(self.pts)[-window - 1:]
        if len(pts) < 3:
            return 0.0
        s1 = (pts[-2][0] - pts[-3][0], pts[-2][1] - pts[-3][1])
        s2 = (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
        if math.hypot(*s1) < self.move_eps or math.hypot(*s2) < self.move_eps:
            return 0.0
        return _angle(s1, s2)

    def reversal(self, window=14):
        """Angle between the heading over the FIRST third of the window and the
        LAST third. ~pi (180 deg) means the track turned around — the U-turn
        signature. (First/last third, not halves, so a full U-turn reads ~180 deg
        rather than the ~90 deg the two chords of a semicircle would give.)"""
        pts = list(self.pts)[-window - 1:]
        if len(pts) < 4:
            return 0.0
        q = max(1, len(pts) // 3)
        early = (pts[q][0] - pts[0][0], pts[q][1] - pts[0][1])
        late = (pts[-1][0] - pts[-1 - q][0], pts[-1][1] - pts[-1 - q][1])
        if math.hypot(*early) < self.move_eps or math.hypot(*late) < self.move_eps:
            return 0.0
        return _angle(early, late)


class FlowField:
    """Grid of learned local travel directions (speed-weighted EMA of headings)."""

    def __init__(self, cols=8, rows=8, alpha=0.1, min_speed=2.0,
                 warmup=5, mag_min=0.15):
        self.cols, self.rows = cols, rows
        self.alpha = alpha            # EMA rate
        self.min_speed = min_speed    # ignore near-stationary tracks when learning
        self.warmup = warmup          # samples a cell needs before it's trusted
        self.mag_min = mag_min        # EMA magnitude needed (low == conflicting dirs)
        self.cells = {}               # (col,row) -> {"vec": (x,y), "n": int}

    def _cell(self, x, y, w, h):
        return (min(self.cols - 1, max(0, int(x / max(1, w) * self.cols))),
                min(self.rows - 1, max(0, int(y / max(1, h) * self.rows))))

    def update(self, x, y, heading, speed, w, h):
        if heading is None or speed < self.min_speed:
            return
        c = self.cells.setdefault(self._cell(x, y, w, h), {"vec": (0.0, 0.0), "n": 0})
        c["vec"] = ((1 - self.alpha) * c["vec"][0] + self.alpha * heading[0],
                    (1 - self.alpha) * c["vec"][1] + self.alpha * heading[1])
        c["n"] += 1

    def legal_dir(self, x, y, w, h):
        """Learned legal direction at (x,y), or None if not yet confident there."""
        c = self.cells.get(self._cell(x, y, w, h))
        if not c or c["n"] < self.warmup:
            return None
        return _norm(c["vec"]) if math.hypot(*c["vec"]) >= self.mag_min else None


class MotionModel:
    """Shared per-frame motion authority: per-track trajectories + the flow field.

    The pipeline calls ``update(detections, (W, H))`` once per frame; the direction
    monitors then query heading / curvature / learned legal direction by track id.
    """

    def __init__(self, traj_len=30, flow=None):
        self.traj = defaultdict(lambda: TrackTrajectory(traj_len))
        self.flow = flow or FlowField()
        self.w = self.h = 0

    def update(self, detections, frame_wh):
        self.w, self.h = frame_wh
        for d in detections:
            if d.track_id is None:
                continue
            cx, cy = d.center
            t = self.traj[d.track_id]
            t.add(cx, cy)
            self.flow.update(cx, cy, t.heading(), t.speed(), self.w, self.h)

    # ---- per-track queries -------------------------------------------------
    def heading(self, tid, window=6):
        t = self.traj.get(tid)
        return t.heading(window) if t else None

    def speed(self, tid):
        t = self.traj.get(tid)
        return t.speed() if t else 0.0

    def path_length(self, tid, window=12):
        t = self.traj.get(tid)
        return t.path_length(window) if t else 0.0

    def turn_rate(self, tid):
        t = self.traj.get(tid)
        return t.turn_rate() if t else 0.0

    def reversal(self, tid):
        t = self.traj.get(tid)
        return t.reversal() if t else 0.0

    def legal_dir(self, tid):
        """The learned legal direction at this track's current position."""
        t = self.traj.get(tid)
        if not t or not len(t):
            return None
        cx, cy = t.pts[-1]
        return self.flow.legal_dir(cx, cy, self.w, self.h)
