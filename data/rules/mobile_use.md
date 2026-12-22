# Mobile-Phone Use While Driving

**Violation code:** `MOBILE_USE`
**Applies to:** Drivers of all vehicles and riders of two-wheelers

## Legal basis
- **Motor Vehicles Act, 1988 — Section 184(C)** (Amendment Act, 2019): using a
  handheld communication device while driving is dangerous driving.
- **CMVR Rule 21(25):** using a mobile phone while driving is ground for licence
  action.
- **Penalty:** **₹1,000** (first offence) / **₹10,000** (subsequent) under the
  dangerous-driving provision; possible licence suspension.
- *Hands-free / navigation mounted use is generally permitted; handheld is not.*

## What constitutes the violation
- A driver or rider **holding a phone to the ear** or **in front of the face /
  handlebars** while the vehicle is in motion.

## Detection criteria (for the CV system)
- **Appearance**, single-crop decidable, but hard: the hand/phone is small, often
  occluded by the windshield (cars) or by the helmet/arm (riders).
- Localize the **driver/front occupant** (cabin region of a four-wheeler) or each
  **rider** (upper body of a two-wheeler); ask the VLM whether a phone is held.
- Glare, tint, distance or a hand merely near the ear → **abstain** (do not guess).

## Confidence and review guidance
- Easily confused (scratching the head, sun visor), so a confirmed detection is
  flagged at modest confidence → **REVIEW**, not an automatic fine.
- Abstain (no violation) whenever the view is unclear.

## Evidence requirements
- Annotated crop of the driver/rider with the phone.
- Imaging condition note (clear/glare).
- Linked plate, timestamp, camera ID.

## References
- Motor Vehicles Act, 1988, s. 184(C); CMVR Rule 21(25)
