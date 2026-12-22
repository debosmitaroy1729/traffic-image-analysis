# Jaywalking — Pedestrian on the Carriageway

**Violation code:** `JAYWALKING`
**Applies to:** Pedestrians

## Legal basis
- **Rules of the Road Regulations, 1989 — Rule 8 & Rule 15:** pedestrians must use
  footpaths and designated crossings; crossing/standing on the carriageway away
  from a crossing obstructs traffic and is unsafe.
- **Motor Vehicles Act, 1988 — Section 177** general penalty (where enforced
  against pedestrians) — typically a nominal **₹500**.
- In practice this is treated primarily as a **safety alert** for operators rather
  than a fine; enforcement against pedestrians varies widely.

## What constitutes the violation
- A pedestrian **on the carriageway** (vehicle roadway) **away from** a marked
  crossing / pedestrian signal, for more than a momentary instant.

## Detection criteria (for the CV system)
- A different actor from every other check: the offender is a **person**, not a
  vehicle.
- Requires the **Camera Context Store**: a `road_zone` polygon (the carriageway)
  and optionally a `crosswalk` polygon (the legal crossing, carved out).
- A tracked person whose **ground-contact point** lies inside `road_zone` but NOT
  inside `crosswalk`, for a few consecutive frames (dwell, to reject a single
  noisy frame) → JAYWALKING.
- No `road_zone` for the camera → **DEFER**.

## Confidence and review guidance
- Flagged at modest confidence → **REVIEW / safety alert**, not an automatic fine.
- People briefly at the kerb edge or on a crossing are excluded by the zone logic
  and the dwell requirement.

## Evidence requirements
- Annotated frame with the road-zone / crosswalk overlay and the pedestrian.
- Timestamps across the dwell, camera ID.

## References
- Rules of the Road Regulations, 1989, rr. 8, 15
- Motor Vehicles Act, 1988, s. 177
