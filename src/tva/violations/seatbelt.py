"""Seat-belt non-compliance check (appearance, single-crop decidable).

The hardest appearance violation: the occupant sits BEHIND the windshield, so
glare, tint and reflection routinely hide the belt. We therefore:

  - localise the cabin/windshield region (upper half of the four-wheeler box),
  - run the de-glare preprocessing branch on that crop,
  - ask the VLM whether a diagonal sash is visible across the driver's torso.

Per the design contract we ABSTAIN rather than guess: the VLM returns belt=null
on glare/tint/darkness, which yields no violation. A confirmed "no belt" is
flagged at a deliberately modest confidence so it routes to REVIEW (precision
into AUTO_ISSUE), not an automatic fine.
"""

from tva.common.schemas import Violation
from tva.scene.enhance import preprocess

FOUR_WHEELERS = {"car", "truck", "bus"}

# below CONF_AUTO (0.7) on purpose -> seat-belt findings default to REVIEW
SEATBELT_CONF = 0.6

SEATBELT_ROLE = (
    "You check car seat-belt compliance from a cropped image of a vehicle's "
    "windshield / front cabin. Reply ONLY JSON: {\"belt\": true|false|null}. "
    "belt=false ONLY if you can clearly see the driver's torso with NO diagonal "
    "seat-belt sash across it. belt=true if the diagonal sash is visible. "
    "belt=null if glare, tint, reflection, darkness or occlusion stop you from "
    "seeing the torso clearly — abstain rather than guess."
)


def check_seatbelt(image, actors, vlm):
    """For each four-wheeler, ask the VLM if the driver wears a seat belt.

    Only a clear, confident "no belt" becomes a violation; anything the VLM
    can't read through the windshield is abstained on (no violation)."""
    h, w = image.shape[:2]
    violations = []
    for a in actors:
        v = a.vehicle
        if v.cls_name not in FOUR_WHEELERS:
            continue
        wy2 = v.y1 + int(v.height * 0.5)               # cabin/windshield region
        crop = image[max(0, v.y1):min(h, wy2), max(0, v.x1):min(w, v.x2)]
        if crop.size == 0:
            continue
        try:
            deglared = preprocess(crop, "GLARE")        # suppress windshield glare
            ans = vlm.ask_json("Is the driver wearing a seat belt?", image=deglared)
        except Exception:
            continue                                    # VLM down -> skip (abstain)
        if ans.get("belt") is False:
            violations.append(Violation(
                type="SEATBELT", confidence=SEATBELT_CONF,
                x1=v.x1, y1=v.y1, x2=v.x2, y2=wy2,
                note=f"driver without seat belt ({v.cls_name})"))
    return violations
