# Triple Riding (Overloading a Two-Wheeler)

**Violation code:** `TRIPLE_RIDING`
**Applies to:** Motorcycles, scooters, mopeds (two-wheelers)

## Legal basis
- **Motor Vehicles Act, 1988 — Section 128** ("Safety measures for drivers and pillion riders"): the driver of a two-wheeled motorcycle shall not carry **more than one person** in addition to himself. I.e. the legal maximum is **two persons** (rider + one pillion).
- **Penalty — Section 194C** (Amendment Act, 2019): fine of **₹1,000** for violation of safety measures for motorcycles. Some states attach licence disqualification for repeat offences.

## What constitutes the violation
- **Three or more persons** on a single two-wheeler in a public place.
- Counts the rider plus all pillion passengers.
- Applies whether passengers are adults or older children (see exemptions).

## The legal threshold
- **2 persons (rider + 1 pillion) = LEGAL.** This is the baseline and must never be flagged.
- **3 or more = VIOLATION.**
- The entire detection problem is accurate counting around the **2 ↔ 3 boundary**.

## Exemptions and edge cases
- **Small children** held by an adult: enforcement is discretionary in many states; a count of "3 but one is an infant/small child" should be routed to human review, not auto-fined.
- Sidecars are not pillion seats (separate provision).
- Occluded pillion: a third rider directly behind another is often hidden in 2D — count by **distinct heads**, not bodies, to avoid undercounting.

## Detection criteria (for the CV system)
- Build the actor graph: associate each person to the two-wheeler by **hip keypoint containment** (pose), not raw box overlap — this prevents pedestrians behind the bike being counted.
- Count **distinct heads** over the two-wheeler region (occlusion-robust). The head count is the authority; cross-check against the body/rider count.
- Decision rule:
  - heads ≤ 2 → LEGAL
  - heads ≥ 3 and head/body counts agree → TRIPLE_RIDING
  - heads ≥ 3 but counters disagree (borderline) → REVIEW
- Deduplicate overlapping person detections by **keypoint similarity** (tightly packed real riders differ in pose; a duplicate detection does not).

## Confidence and review guidance
- Auto-issue only when head count is unambiguous (clearly ≥ 3) and plate is readable.
- Route to REVIEW on: partial third head, possible child, count disagreement, heavy occlusion.

## Evidence requirements
- Annotated crop showing the two-wheeler with all riders.
- Head count and the rationale (heads vs bodies).
- Linked plate, timestamp, camera ID.

## References
- Motor Vehicles Act, 1988, ss. 128, 194C
- State transport rules for child-pillion exemptions.
