"""Offline smoke test for the geometry/sequence violations: monitors + context +
geometry + the motion/heading model.

No models, no API, no torch — exercises only the decision logic with stub
Detections so it runs anywhere."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tva.common.geometry import point_in_poly
from tva.common.schemas import Detection, VehicleActor
from tva.context.store import CameraContext
from tva.perception.motion import FlowField, MotionModel
from tva.violations.direction import DirectionMonitor, UTurnMonitor
from tva.violations.orientation import check_orientation
from tva.violations.parking import ParkingMonitor
from tva.violations.phone import check_phone_use
from tva.violations.pedestrian import JaywalkMonitor
from tva.violations.signal import SignalMonitor, StopLineMonitor
from tva.violations.speed import SpeedMonitor

WH = (1280, 720)


def det(tid, cx, cy, cls="car", half=20):
    return Detection(cls_id=0, cls_name=cls, confidence=0.9,
                     x1=cx - half, y1=cy - half, x2=cx + half, y2=cy + half,
                     track_id=tid)


class FakeVLM:
    """Returns a fixed JSON answer — exercises decision logic without an API."""
    def __init__(self, answer):
        self.answer = answer

    def ask_json(self, prompt, image=None):
        return self.answer


def test_point_in_poly():
    poly = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_poly((5, 5), poly) is True
    assert point_in_poly((15, 5), poly) is False
    print("point_in_poly: OK")


def test_context_props():
    bare = CameraContext("x")
    assert not (bare.calibrated or bare.has_direction or bare.has_parking_zone
                or bare.has_uturn_zone)
    full = CameraContext("y", stop_line=((0, 100), (200, 100)), travel_dir=(0, 1),
                         no_parking=((0, 0), (50, 0), (50, 50)),
                         no_uturn=((0, 0), (50, 0), (50, 50)),
                         road_zone=((0, 0), (50, 0), (50, 50)),
                         scale_mps=0.05, speed_limit_kmh=50)
    assert (full.calibrated and full.has_direction and full.has_parking_zone
            and full.has_uturn_zone and full.has_road_zone and full.has_speed)
    assert not CameraContext("z", scale_mps=0.05).has_speed   # needs limit too
    print("CameraContext props: OK")


def test_wrong_side():
    # legal flow = downward; a vehicle moving UP opposes it
    ctx = CameraContext("c", travel_dir=(0, 1))
    motion = MotionModel()
    mon = DirectionMonitor(ctx, motion)
    out = []
    for cy in range(420, 200, -20):                  # moving up, straight
        dets = [det(1, 600, cy)]
        motion.update(dets, WH)
        out += mon.update(dets)
    assert out and out[0][0].type == "WRONG_SIDE", out
    assert out[0][0].confidence == 0.85, "calibrated -> auto-issuable conf"

    # a vehicle moving WITH the flow (downward) must NOT flag
    motion2 = MotionModel()
    mon2 = DirectionMonitor(CameraContext("c", travel_dir=(0, 1)), motion2)
    res = []
    for cy in range(220, 440, 20):
        dets = [det(2, 600, cy)]
        motion2.update(dets, WH)
        res += mon2.update(dets)
    assert not res, res
    print("WRONG_SIDE: OK (flags sustained against-flow, ignores with-flow)")


def test_uturn_not_wrong_side():
    # a U-turn momentarily moves against flow, but its CURVATURE must keep it from
    # being charged as wrong-side. travel_dir downward.
    ctx = CameraContext("c", travel_dir=(0, 1))
    motion = MotionModel()
    wrong = DirectionMonitor(ctx, motion)
    path = [(540, 460), (575, 460), (610, 460), (640, 470), (660, 488),
            (665, 510), (648, 530), (615, 542), (580, 542), (545, 542)]
    flagged = []
    for (cx, cy) in path:
        dets = [det(7, cx, cy)]
        motion.update(dets, WH)
        flagged += wrong.update(dets)
    assert not flagged, f"U-turn must not be charged as wrong-side: {flagged}"
    print("U-TURN vs WRONG_SIDE: OK (curvature rejects the false positive)")


def test_illegal_uturn():
    zone = ((500, 440), (720, 440), (720, 580), (500, 580))
    path = [(540, 460), (575, 460), (610, 460), (640, 470), (660, 488),
            (665, 510), (648, 530), (615, 542), (580, 542), (545, 542)]
    # with a no-U-turn zone -> flagged
    motion = MotionModel()
    mon = UTurnMonitor(CameraContext("c", no_uturn=zone), motion)
    out = []
    for (cx, cy) in path:
        dets = [det(8, cx, cy)]
        motion.update(dets, WH)
        out += mon.update(dets)
    assert out and out[0][0].type == "ILLEGAL_UTURN", out
    # no zone -> defers (U-turns legal here)
    motion2 = MotionModel()
    mon2 = UTurnMonitor(CameraContext("c"), motion2)
    res = []
    for (cx, cy) in path:
        dets = [det(9, cx, cy)]
        motion2.update(dets, WH)
        res += mon2.update(dets)
    assert not res, res
    print("ILLEGAL_UTURN: OK (flags reversal in zone, defers without a zone)")


def test_flow_learning():
    # NO travel_dir -> wrong-side must fall back to the LEARNED flow field.
    motion = MotionModel(flow=FlowField(warmup=3, mag_min=0.1))
    w, h = WH
    # saturate a column of cells at x~600 with downward flow (traffic consensus)
    for cy in range(150, 620, 40):
        for _ in range(8):
            motion.flow.update(600, cy, (0, 1), 6.0, w, h)
    ctx = CameraContext("c")                          # uncalibrated
    mon = DirectionMonitor(ctx, motion)
    out = []
    for cy in range(560, 200, -20):                   # offender moving up the column
        dets = [det(20, 600, cy)]
        motion.update(dets, WH)
        out += mon.update(dets)
    assert out and out[0][0].type == "WRONG_SIDE", out
    assert out[0][0].confidence == 0.6, "learned-flow finding -> REVIEW conf"
    print("FLOW LEARNING: OK (wrong-side via learned flow on an uncalibrated camera)")


def test_parking():
    zone = ((0, 500), (300, 500), (300, 700), (0, 700))
    ctx = CameraContext("c", no_parking=zone)
    mon = ParkingMonitor(ctx, move_eps=12, dwell_frames=5)
    out = []
    for _ in range(8):                                # stays put inside the zone
        out += mon.update([det(1, 130, 625)])         # foot ~ (130, 645) in zone
    assert out and out[0][0].type == "ILLEGAL_PARKING", out
    mon2 = ParkingMonitor(ctx, move_eps=12, dwell_frames=5)
    res = []
    for i in range(8):
        res += mon2.update([det(2, 130 + i * 40, 625)])   # moving -> never dwells
    assert not res, res
    mon3 = ParkingMonitor(CameraContext("c"), dwell_frames=5)
    for _ in range(8):
        assert mon3.update([det(4, 130, 625)]) == []
    print("ILLEGAL_PARKING: OK (flags dwelling, ignores moving, defers no-zone)")


def test_stop_line():
    ctx = CameraContext("c", stop_line=((0, 100), (200, 100)), travel_dir=(0, 1))
    mon = StopLineMonitor(ctx, move_eps=12)
    mon.update([det(1, 100, 130)], "RED")             # foot y=150, past line, seed
    out = mon.update([det(1, 100, 130)], "RED")       # no motion -> still
    assert out and out[0][0].type == "STOP_LINE", out
    mon2 = StopLineMonitor(ctx)
    mon2.update([det(2, 100, 60)], "RED")             # foot y=80, behind line
    assert mon2.update([det(2, 100, 60)], "RED") == []
    mon3 = StopLineMonitor(ctx)
    mon3.update([det(3, 100, 130)], "GREEN")
    assert mon3.update([det(3, 100, 130)], "GREEN") == []
    print("STOP_LINE: OK (flags stopped-past-line on RED, ignores behind/green)")


def test_red_light_still_works():
    ctx = CameraContext("c", stop_line=((0, 100), (200, 100)), travel_dir=(0, 1))
    mon = SignalMonitor(ctx)
    mon.update([det(1, 100, 60)], "RED")              # foot y=80, above line
    out = mon.update([det(1, 100, 130)], "RED")       # foot y=150, crossed
    assert out and out[0][0].type == "RED_LIGHT", out
    print("RED_LIGHT (regression): OK")


def test_overspeed():
    ctx = CameraContext("c", scale_mps=0.05, speed_limit_kmh=50)  # 1 px/f ~ 1.8 km/h
    motion = MotionModel()
    mon = SpeedMonitor(ctx, motion, fps=10, margin_kmh=5)
    out = []
    for i in range(14):                               # ~35 px/frame -> ~63 km/h
        dets = [det(1, 200 + i * 35, 400)]
        motion.update(dets, WH)
        out += mon.update(dets)
    assert out and out[0][0].type == "OVERSPEED", out
    # a slow vehicle (~10 px/frame -> ~18 km/h) must NOT flag
    motion2 = MotionModel()
    mon2 = SpeedMonitor(ctx, motion2, fps=10)
    res = []
    for i in range(14):
        dets = [det(2, 200 + i * 10, 400)]
        motion2.update(dets, WH)
        res += mon2.update(dets)
    assert not res, res
    # no scale/limit -> defer
    mon3 = SpeedMonitor(CameraContext("c"), MotionModel(), fps=10)
    assert mon3.update([det(3, 200, 400)]) == []
    print("OVERSPEED: OK (flags fast, ignores slow, defers uncalibrated)")


def test_jaywalking():
    road = ((300, 300), (1000, 300), (1000, 700), (300, 700))
    cross = ((300, 300), (1000, 300), (1000, 360), (300, 360))
    ctx = CameraContext("c", road_zone=road, crosswalk=cross)
    mon = JaywalkMonitor(ctx, confirm=3)
    out = []
    for _ in range(5):                                # person standing in the road
        out += mon.update([det(1, 600, 500, cls="person")])
    assert out and out[0][0].type == "JAYWALKING", out
    # a person on the crosswalk must NOT flag
    mon2 = JaywalkMonitor(ctx, confirm=3)
    res = []
    for _ in range(5):
        res += mon2.update([det(2, 600, 330, cls="person")])   # foot ~y=350, on cross
    assert not res, res
    # a vehicle in the road is not a pedestrian -> ignored
    mon3 = JaywalkMonitor(ctx, confirm=3)
    for _ in range(5):
        assert mon3.update([det(3, 600, 500, cls="car")]) == []
    print("JAYWALKING: OK (flags pedestrian on road, ignores crosswalk + vehicles)")


def _actor(cls, cx, cy, half=40):
    return VehicleActor(vehicle=det(1, cx, cy, cls=cls, half=half))


def test_orientation():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    actors = [_actor("car", 600, 400)]
    # legal travel is downward; VLM says the car faces UP -> wrong-way
    out = check_orientation(img, actors, (0, 1), FakeVLM({"facing": "up"}))
    assert out and out[0].type == "WRONG_SIDE", out
    # faces down (with flow) -> no violation
    assert check_orientation(img, actors, (0, 1), FakeVLM({"facing": "down"})) == []
    # unclear -> abstain
    assert check_orientation(img, actors, (0, 1), FakeVLM({"facing": "unclear"})) == []
    # no reference direction -> nothing
    assert check_orientation(img, actors, None, FakeVLM({"facing": "up"})) == []
    print("ORIENTATION (static wrong-way): OK (flags against-facing, abstains)")


def test_phone_use():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    actors = [_actor("car", 600, 400)]
    out = check_phone_use(img, actors, FakeVLM({"phone": True}))
    assert out and out[0].type == "MOBILE_USE", out
    assert check_phone_use(img, actors, FakeVLM({"phone": False})) == []
    assert check_phone_use(img, actors, FakeVLM({"phone": None})) == []
    print("MOBILE_USE: OK (flags phone, abstains otherwise)")


if __name__ == "__main__":
    test_point_in_poly()
    test_context_props()
    test_wrong_side()
    test_uturn_not_wrong_side()
    test_illegal_uturn()
    test_flow_learning()
    test_parking()
    test_stop_line()
    test_red_light_still_works()
    test_overspeed()
    test_jaywalking()
    test_orientation()
    test_phone_use()
    print("\nALL VIOLATION SMOKE TESTS PASSED")
