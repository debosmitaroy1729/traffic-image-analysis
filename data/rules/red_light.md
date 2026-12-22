# Red-Light Violation (Signal Jumping)

**Violation code:** `RED_LIGHT`
**Applies to:** All vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 119** ("Duty to obey traffic signs"): every driver shall obey mandatory traffic signs and signals.
- **Penalty:** under **Section 177** (general, ₹500 first / ₹1,500 subsequent) for minor cases, escalating to **Section 184** (dangerous driving, ₹1,000–₹5,000) where signal jumping endangers others.

## What constitutes the violation
- A vehicle **crossing the stop line / entering the intersection while the signal is RED** for its direction.
- Amber/yellow is a caution phase, not generally penalised unless combined with the line crossing after red onset.

## Why this is hard (decidability)
- **Requires correlation of two facts:** (1) the signal state was RED, and (2) the vehicle moved across the line during red.
- This is fundamentally **SEQUENCE**-decidable: a single frame cannot prove the vehicle *moved through* during red.
- Also needs the **signal head** to be visible in frame and its state readable.

## Detection criteria (for the CV system)
- Requires the **Camera Context Store**: the **signal ROI** (where the light is) and the **stop-line polygon**.
- Read the signal state from the signal ROI (red/amber/green).
- Across ≥2 frames, detect the vehicle crossing the stop-line polygon while state = RED.
- If the signal ROI is not defined for the camera, or only one frame is available → **DEFER**.

## Confidence and review guidance
- Single frame → DEFER (cannot establish movement during red).
- Signal not visible / state ambiguous → DEFER.
- Confirm only with: red state read + vehicle box crossing stop line in sequence.

## Evidence requirements
- Frame(s) showing signal RED and the vehicle past the stop line.
- The stop-line and signal-ROI references used.
- Linked plate, timestamps, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 119, 177, 184
