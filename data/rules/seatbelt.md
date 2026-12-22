# Seatbelt Non-Compliance

**Violation code:** `SEATBELT`
**Applies to:** Drivers and occupants of cars and other four-wheelers

## Legal basis
- **Motor Vehicles Act, 1988 — Section 138(3) / CMVR Rule 138**: wearing of seat belts is mandatory for the driver and the person seated in the front seat (and, post-2022 notifications, for rear occupants in many states).
- **Penalty — Section 194B** (Amendment Act, 2019): fine of **₹1,000** for the driver/occupant not wearing a seat belt.

## What constitutes the violation
- Driver or front-seat occupant of a moving four-wheeler without the seat belt worn across the torso.
- A belt worn **behind the back or under the arm** (defeating its purpose) is treated as non-compliance where visible.

## Exemptions and edge cases
- Vehicles not fitted with seat belts by design (very old/exempt categories).
- Reversing vehicles (limited contexts).
- Rear-seat belt enforcement varies by state and notification date.

## Detection criteria (for the CV system)
- This is one of the **hardest** appearance violations because the occupant is behind the **windshield**: glare, reflections, and tint obscure the belt.
- Detect the vehicle and localize the **driver/front occupant** through the windshield.
- Look for the diagonal **sash band** across the torso.
- Glare is a major failure mode → apply the de-glare preprocessing branch before classifying.

## Confidence and review guidance
- Windshield reflection or tint → **abstain / REVIEW** rather than guess.
- Low light / night → recall drops sharply; prefer review.
- Auto-issue only with a clear, unobstructed torso view confirming belt absent.

## Evidence requirements
- Annotated crop of the occupant region through the windshield.
- Linked plate, timestamp, camera ID.
- Note the imaging condition (glare/clear) in the record.

## References
- Motor Vehicles Act, 1988, s. 194B; CMVR Rule 138
- State notifications on rear-seat-belt enforcement.
