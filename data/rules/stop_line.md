# Stop-Line Violation

**Violation code:** `STOP_LINE`
**Applies to:** All vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 119** ("Duty to obey traffic signs"): drivers must stop **behind the stop line** when required by signal or sign.
- **Penalty:** **Section 177** general penalty — **₹500** (first offence) / **₹1,500** (subsequent). Often issued alongside a red-light violation.

## What constitutes the violation
- A vehicle whose front has **crossed/encroached the marked stop line** while required to stop (signal red, or a STOP sign / pedestrian crossing requiring halt).
- "Rolling stops" past the line during a red phase.

## Distinction from red-light
- **Stop-line:** the vehicle stopped, but **beyond** the line (encroachment into the crossing/box).
- **Red-light:** the vehicle **proceeded through** the intersection during red.
- They frequently co-occur and may be issued together.

## Why this is hard (decidability)
- **GEOMETRY**-decidable from a single frame **if** the stop line is known: does the vehicle's front bumper cross the stop-line polygon?
- Needs the **Camera Context Store** stop-line polygon (faded real-world lines can't be trusted from pixels alone).
- Whether a halt was *required* still depends on signal state (couple with signal ROI for full certainty).

## Detection criteria (for the CV system)
- Requires the stop-line **polygon** from the camera scene model.
- Compute the vehicle's ground-contact / front edge; test crossing of the stop-line polygon.
- With a homography, report the **measured distance** past the line as supporting evidence.
- If the stop line is undefined for the camera → **DEFER**.

## Confidence and review guidance
- Clear crossing of a defined stop-line polygon → can auto-issue (with plate).
- Faint/occluded line, or no scene model → DEFER/REVIEW.

## Evidence requirements
- Annotated frame with the stop-line overlay and the vehicle's encroachment.
- Measured encroachment distance (if homography available).
- Linked plate, timestamp, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 119, 177
