# Illegal / Obstructive Parking

**Violation code:** `ILLEGAL_PARKING`
**Applies to:** All vehicles

## Legal basis
- **Motor Vehicles Act, 1988 — Section 122** ("Leaving vehicle in dangerous position"): no person shall cause or allow a vehicle to remain at rest in a position causing danger, obstruction, or undue inconvenience.
- **Section 127** allows removal/towing of such vehicles.
- **Penalty:** **Section 177** general penalty — **₹500** (first) / **₹1,500** (subsequent). No-parking zone fines vary by municipal/state rules.

## What constitutes the violation
- A **stationary** vehicle in a **no-parking zone**, on a footpath, at a bus stop, blocking a driveway/fire lane, double-parked, or in a position obstructing traffic/pedestrians.
- Time-restricted zones: legal at some hours, illegal at others (e.g., no parking 8am–8pm).

## Why this is hard (decidability)
- **GEOMETRY + context**: requires the **no-parking zone polygon** and any **time schedule** from the camera scene model.
- Must establish the vehicle is **parked/stationary**, not merely stopped in traffic — ideally confirmed over time (a short dwell, or multi-frame persistence).
- Loading/unloading and emergency stops may be permitted briefly.

## Detection criteria (for the CV system)
- Requires the **Camera Context Store**: no-parking zone polygon(s) + allowed-time windows.
- Detect the vehicle; compute its ground footprint; test intersection with the no-parking polygon.
- Confirm **stationarity** (no motion across frames / dwell beyond a threshold).
- Check the **time of capture** against the zone's allowed window.
- If zone polygon/schedule undefined, or stationarity unconfirmed → **DEFER**.

## Exemptions and edge cases
- Emergency vehicles, brief loading/unloading, breakdowns.
- Authorised/permit parking bays.
- A vehicle merely halted in a traffic queue is **not** parking.

## Confidence and review guidance
- Confirmed stationary vehicle inside a defined no-parking polygon during a restricted window → can auto-issue.
- Short dwell, ambiguous zone, or possible loading → REVIEW.

## Evidence requirements
- Annotated frame with the no-parking zone overlay and the vehicle footprint.
- Dwell/stationarity evidence (timestamps across frames).
- Linked plate, capture time vs allowed window, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 122, 127, 177
- Local municipal no-parking notifications.
