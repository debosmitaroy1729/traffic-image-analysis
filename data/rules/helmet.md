# Helmet Non-Compliance

**Violation code:** `HELMET`
**Applies to:** Two-wheeler rider and pillion passenger

## Legal basis
- **Motor Vehicles Act, 1988 — Section 129** ("Wearing of protective headgear"): every person driving or riding (otherwise than in a side-car) on a motorcycle of any class or description shall, while in a public place, wear protective headgear conforming to BIS standards (IS 4151). The helmet must be securely fastened with a chin strap.
- **Penalty — Section 194D** (as amended by the Motor Vehicles (Amendment) Act, 2019): fine of **₹1,000** and **disqualification of the driving licence for three months**.

## What constitutes the violation
- Rider OR pillion on a moving/operating two-wheeler in a public place without a fastened helmet.
- A helmet worn but **not fastened** (chin strap loose/undone) is still a violation in most jurisdictions.
- Carrying a helmet (on the arm, tank, or hook) without wearing it is a violation.

## Exemptions and edge cases
- **Sikh persons wearing a turban** are exempted under Section 129 proviso.
- **Children below 4 years** of age — pillion helmet rules vary by state; many states now mandate child helmets above 4 years.
- A **cap, hat, turban, or headscarf is NOT a helmet** — these must not be classified as compliant.
- Stationary two-wheelers (parked, engine off, pushed by hand) are generally out of scope.

## Detection criteria (for the CV system)
- Detect each **person on a two-wheeler** (rider + pillion) via the actor graph.
- For each rider's **head region**, classify helmet present / absent.
- A helmet is a hard, rounded shell covering the crown; distinguish from turbans/caps/hair.
- Per-rider decision: each unhelmeted rider is a **separate** count under the same violation event.

## Confidence and review guidance
- High confidence: clear, frontal/side head with unobstructed view → may auto-issue if plate readable.
- Route to **REVIEW** when: head occluded, motion blur, possible turban (exemption), or low classifier confidence.
- Never fabricate: if the head is not clearly visible, abstain.

## Evidence requirements
- Annotated crop showing the rider's head and the two-wheeler.
- Linked license plate of the **same** two-wheeler.
- Timestamp, camera ID, per-rider helmet status.

## References
- Motor Vehicles Act, 1988, ss. 129, 194D
- BIS IS 4151:2015 (Protective helmets for motor vehicle riders)
- State-level fines vary; ₹1,000 is the central amended figure.
