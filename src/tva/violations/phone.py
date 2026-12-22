"""Mobile-phone use while driving (appearance, single-crop decidable).

A VLM appearance check in the same spirit as the seat-belt one: for the driver of
a four-wheeler (through the windshield) and for each rider of a two-wheeler, ask
whether they are holding / talking on a phone. It's a hard, easily-confused cue
(a hand near the ear, sun-visor, etc.), so we ABSTAIN on anything unclear
(`phone=null`) and flag a confirmed yes at a modest confidence -> REVIEW.
"""

from tva.common.schemas import Violation
from tva.perception.actor_graph import TWO_WHEELERS

FOUR_WHEELERS = {"car", "truck", "bus"}

PHONE_ROLE = (
    "You check whether a driver/rider in a cropped traffic image is using a mobile "
    "phone. Reply ONLY JSON: {\"phone\": true|false|null}. phone=true ONLY if a "
    "hand is clearly holding a phone to the ear or in front of the face/handlebars; "
    "phone=false if clearly not; phone=null if you cannot tell (occlusion, glare, "
    "distance) — abstain rather than guess."
)


def _asks_phone(vlm, crop):
    if crop.size == 0:
        return False
    try:
        return vlm.ask_json("Is this driver/rider using a mobile phone?",
                            image=crop).get("phone") is True
    except Exception:
        return False                                 # VLM down -> abstain


def check_phone_use(image, actors, vlm):
    """Per driver (four-wheeler cabin) / rider (two-wheeler), flag phone use."""
    h, w = image.shape[:2]
    out = []
    for a in actors:
        v = a.vehicle
        if v.cls_name in FOUR_WHEELERS:
            wy2 = v.y1 + int(v.height * 0.5)         # cabin / windshield region
            crop = image[max(0, v.y1):min(h, wy2), max(0, v.x1):min(w, v.x2)]
            if _asks_phone(vlm, crop):
                out.append(Violation(type="MOBILE_USE", confidence=0.6,
                                     x1=v.x1, y1=v.y1, x2=v.x2, y2=wy2,
                                     note=f"driver using a mobile phone ({v.cls_name})"))
        elif v.cls_name in TWO_WHEELERS:
            for r in a.riders:
                hy2 = r.y1 + int(r.height * 0.5)     # rider head / upper body
                crop = image[max(0, r.y1):min(h, hy2), max(0, r.x1):min(w, r.x2)]
                if _asks_phone(vlm, crop):
                    out.append(Violation(type="MOBILE_USE", confidence=0.6,
                                         x1=r.x1, y1=r.y1, x2=r.x2, y2=hy2,
                                         note="rider using a mobile phone"))
    return out
