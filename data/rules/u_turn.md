# Illegal U-Turn

**Violation code:** `ILLEGAL_UTURN`
**Applies to:** All vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 119** ("Duty to obey traffic signs"): a
  U-turn made where a **"No U-Turn"** sign or road marking prohibits it is an
  offence; making a U-turn dangerously also engages **Section 184** (dangerous
  driving).
- **Rules of the Road Regulations, 1989 — Rule 12** (turning): a driver shall not
  turn the vehicle so as to reverse its direction where prohibited or where it
  would endanger or obstruct traffic.
- **Penalty:** **Section 177** general penalty — **₹500** (first) / **₹1,500**
  (subsequent); **Section 184** where dangerous — up to **₹5,000**.

## What constitutes the violation
- A vehicle that **reverses its direction of travel** (a ~180° turn) at a point
  where U-turns are prohibited — a signed no-U-turn location, a median opening
  marked against it, or a junction where it is barred.

## Why this is hard (decidability)
- A U-turn is a **maneuver, not a pose**: a single still frame cannot tell a
  U-turn from a vehicle merely facing sideways mid-junction.
- It is a **GEOMETRY + SEQUENCE** decision:
  - SEQUENCE: the track's **heading must reverse** (~180°) over a short arc — a
    large *reversal* angle between its early and late heading.
  - GEOMETRY: the pivot of that arc must fall inside the camera's **no-U-turn
    zone** polygon. Outside such a zone a U-turn is legal → **DEFER**.

## Distinction from wrong-side
- **U-turn:** a transient ~180° *arc* (high path curvature, heading sweeps around).
- **Wrong-side:** a *sustained, roughly straight* run whose heading opposes the
  legal flow. The curvature of the path is what separates them — a legal U-turn
  must NOT be charged as wrong-way, and the curvature gate is exactly what
  prevents that.

## Detection criteria (for the CV system)
- Requires the **Camera Context Store** `no_uturn` polygon.
- Track the vehicle; compute the **reversal** angle between its early-window and
  late-window heading. A reversal ≥ ~137° with the pivot inside the no-U-turn
  polygon → ILLEGAL_UTURN.
- No `no_uturn` zone for the camera, or insufficient track history → **DEFER**.

## Confidence and review guidance
- Clear ~180° reversal inside a defined no-U-turn zone → can auto-issue (with plate).
- Partial turn, ambiguous pivot, or short track → REVIEW.

## Evidence requirements
- The no-U-turn zone reference used.
- The track's reversing trajectory (heading before vs after).
- Linked plate, timestamps, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 119, 177, 184
- Rules of the Road Regulations, 1989, r. 12
