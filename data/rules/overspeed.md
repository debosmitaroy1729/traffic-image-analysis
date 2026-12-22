# Over-Speeding

**Violation code:** `OVERSPEED`
**Applies to:** All motor vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 112** (speed limits) read with **Section
  183** (driving above the prescribed speed).
- **Penalty — Section 183** (Amendment Act, 2019): **₹1,000–₹2,000** for
  light motor vehicles; **₹2,000–₹4,000** for medium/heavy vehicles; enhanced for
  repeat offences and licence consequences.

## What constitutes the violation
- A vehicle travelling **above the posted speed limit** for that road/zone.
- School zones, work zones and some urban stretches carry reduced limits.

## Why this is hard (decidability)
- **SEQUENCE + calibration:** speed is distance over time, so it needs the track
  (multiple frames) AND a **pixel→metre scale** (or homography) plus the sampling
  fps to convert image motion to km/h.
- **Monocular speed from a fixed camera is an ESTIMATE** — perspective foreshortening,
  the measurement point on the vehicle, and frame timing all add error.

## Detection criteria (for the CV system)
- Requires the **Camera Context Store**: `scale_mps` (metres per pixel at the
  measurement band) and a `speed_limit_kmh`.
- Average the track's pixels/frame over a window; convert with the scale and fps;
  flag when it exceeds the limit by a tolerance margin.
- Without a scale or a posted limit → **DEFER**.

## Confidence and review guidance
- Because monocular speed is approximate, a finding is **routed to REVIEW** (a
  human confirms against the measured value in the record), not auto-issued.
- Calibrated radar/LiDAR or a two-line time-over-distance gate would raise this to
  auto-issue — a clean upgrade path.

## Evidence requirements
- The measured speed and the posted limit.
- The scale/calibration reference used.
- Linked plate, timestamps, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 112, 183
