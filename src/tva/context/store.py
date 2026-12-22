"""Load a camera's scene model from config/cameras/<id>.yaml.

This is the per-camera knowledge that geometry violations need but the pixels
don't carry: where the stop line is, where the signal is, the legal direction.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

CAMERAS_DIR = Path("config/cameras")


@dataclass
class CameraContext:
    camera_id: str
    stop_line: tuple = None        # ((x1, y1), (x2, y2))
    signal_roi: tuple = None       # (x1, y1, x2, y2)
    travel_dir: tuple = None       # legal motion direction in image space (dx, dy)
    no_parking: tuple = None       # polygon: ((x1, y1), (x2, y2), ...)
    no_uturn: tuple = None         # polygon where U-turns are prohibited
    road_zone: tuple = None        # carriageway polygon (for jaywalking)
    crosswalk: tuple = None        # crosswalk polygon (excluded from jaywalking)
    scale_mps: float = None        # metres per pixel at the measurement band (speed)
    speed_limit_kmh: float = None  # posted limit (speed)

    @property
    def calibrated(self):
        return self.stop_line is not None

    @property
    def has_direction(self):
        # wrong-side / stop-line need the legal flow vector; absent -> the learned
        # flow field is used instead (wrong-side) or the check DEFERs (stop-line)
        return self.travel_dir is not None

    @property
    def has_parking_zone(self):
        return self.no_parking is not None

    @property
    def has_uturn_zone(self):
        return self.no_uturn is not None

    @property
    def has_road_zone(self):
        return self.road_zone is not None

    @property
    def has_speed(self):
        # over-speed needs a pixel->metre scale AND a posted limit
        return self.scale_mps is not None and self.speed_limit_kmh is not None


def _poly(p):
    return tuple(tuple(pt) for pt in p) if p else None


def load(camera_id, cameras_dir=CAMERAS_DIR):
    f = Path(cameras_dir) / f"{camera_id}.yaml"
    if not f.exists():
        return CameraContext(camera_id)        # uncalibrated -> geometry defers
    d = yaml.safe_load(f.read_text()) or {}
    sl = d.get("stop_line")
    td = d.get("travel_dir")
    return CameraContext(
        camera_id=camera_id,
        stop_line=(tuple(sl[0]), tuple(sl[1])) if sl else None,
        signal_roi=tuple(d["signal_roi"]) if d.get("signal_roi") else None,
        travel_dir=tuple(td) if td else None,
        no_parking=_poly(d.get("no_parking")),
        no_uturn=_poly(d.get("no_uturn")),
        road_zone=_poly(d.get("road_zone")),
        crosswalk=_poly(d.get("crosswalk")),
        scale_mps=d.get("scale_mps"),
        speed_limit_kmh=d.get("speed_limit_kmh"),
    )
