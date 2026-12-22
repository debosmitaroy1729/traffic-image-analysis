"""Static wrong-way via VLM orientation — the tie-break for a STOPPED offender.

The motion-based wrong-side check (violations/direction.py) is blind to a
**stationary** vehicle facing against traffic: with no motion there's no heading.
This closes that gap with an *uncorrelated* second signal — the VLM reads the
vehicle's **facing direction** from its appearance and we compare it to the
camera's legal travel direction. Because orientation alone doesn't prove the
vehicle was *driven* the wrong way (it may be momentarily reversing or parked
facing back), a finding is modest-confidence -> REVIEW, never an auto-fine.

Runs in the agentic worker (it needs a VLM), reusing the crop already in hand.
"""

from tva.common.schemas import Violation
from tva.perception.motion import _norm

# image-space unit vectors for where the FRONT of the vehicle points
_FACING = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

ORIENTATION_ROLE = (
    "You judge which way the FRONT of the main vehicle in a cropped traffic image "
    "points, from the camera's view. Reply ONLY JSON: {\"facing\": "
    "\"up\"|\"down\"|\"left\"|\"right\"|\"unclear\"}. 'up' = the front faces the top "
    "of the image, 'down' = toward the bottom, etc. Use 'unclear' if you cannot "
    "tell — abstain rather than guess."
)


def check_orientation(image, actors, expected_dir, vlm, vehicles=None):
    """Flag a vehicle whose FRONT faces against `expected_dir` (legal travel).

    `expected_dir` is the camera's travel_dir in image space; without it we can't
    decide, so the caller passes None and we return nothing."""
    if expected_dir is None:
        return []
    vehicles = vehicles or {"car", "motorcycle", "bus", "truck", "bicycle"}
    ref = _norm(expected_dir)
    h, w = image.shape[:2]
    out = []
    for a in actors:
        v = a.vehicle
        if v.cls_name not in vehicles:
            continue
        crop = image[max(0, v.y1):min(h, v.y2), max(0, v.x1):min(w, v.x2)]
        if crop.size == 0:
            continue
        try:
            ans = vlm.ask_json("Which way does the front of this vehicle point?",
                               image=crop)
        except Exception:
            continue                                 # VLM down -> abstain
        facing = _FACING.get(ans.get("facing"))
        if facing and (facing[0] * ref[0] + facing[1] * ref[1]) < -0.3:
            out.append(Violation(
                type="WRONG_SIDE", confidence=0.6,    # orientation-only -> REVIEW
                x1=v.x1, y1=v.y1, x2=v.x2, y2=v.y2,
                note=f"vehicle facing against legal travel direction ({v.cls_name})"))
    return out
