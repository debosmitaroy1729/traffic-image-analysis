# Wrong-Side / Wrong-Way Driving

**Violation code:** `WRONG_SIDE`
**Applies to:** All vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 184** ("Driving dangerously"): driving against the authorised direction of flow endangers the public and is dangerous driving.
- **Rules of the Road Regulations, 1989 — Rule 2** (keep left) and **Rule 6** (one-way streets).
- **Penalty:** under Section 184, fine **₹1,000 to ₹5,000**, and/or imprisonment up to 6 months for the first offence; enhanced for repeat offences.

## What constitutes the violation
- A vehicle travelling **opposite to the legal flow** of its lane/carriageway.
- Entering a **one-way** street from the wrong end.
- Driving on the wrong side to overtake or bypass congestion.

## Why this is hard (decidability)
- **Direction is motion, not appearance.** A single still image cannot prove travel direction — a vehicle merely *facing* the wrong way (e.g., parked, or mid U-turn) is not necessarily violating.
- This violation is best classified as **GEOMETRY + SEQUENCE**:
  - GEOMETRY: needs the lane's legal **direction vector** from the camera's scene model.
  - SEQUENCE: needs ≥2 frames to establish actual motion direction.

## Detection criteria (for the CV system)
- Requires the **Camera Context Store**: per-camera lane polygons with an authorised **direction vector**.
- Single frame: estimate heading from vehicle orientation; compare to lane vector. If `angle(heading, lane_vector) > 90°` → candidate.
- Multi-frame (preferred): track the vehicle; if its motion vector opposes the lane vector → confirm.
- Without the scene model or a second frame → **DEFER** (cannot decide).

## Confidence and review guidance
- Single still frame → CANDIDATE / DEFER, never auto-issue.
- Confirm only with sequence-based motion or a calibrated lane model + clear heading.

## Evidence requirements
- The lane direction reference used.
- Two frames (or a track) showing motion against flow, where available.
- Linked plate, timestamps, camera ID.

## References
- Motor Vehicles Act, 1988, s. 184
- Rules of the Road Regulations, 1989, rr. 2, 6
