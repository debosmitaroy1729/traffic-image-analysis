# Traffic Violation Analyzer — Full Pipeline (Deep Dive)

A computer-vision + agentic system that ingests traffic imagery (single images
or live video), detects road users, identifies violations, reads license plates,
cites the applicable law, and produces auditable, routed evidence — in two modes:

- **Single-image** path: an autonomous **ReAct agent** analyzes one image, with
  its reasoning **streamed live** to the UI.
- **Real-time video** path: a **fast detection loop** feeds a **durable job
  queue** drained by **autoscaled, rate-limited agentic workers**.

The guiding philosophy throughout:

> **Specialists detect & measure; the VLM/agent reasons. Abstain when unsure —
> maximize recall into REVIEW, precision into AUTO_ISSUE. A missed violation is a
> deferral; a wrong one is unacceptable.**

---

## 1. Architecture at a glance

```
                          ┌──────────────── CAMERA CONTEXT STORE (per camera) ───────────┐
                          │ stop-line polygon · lane vectors · signal ROI · homography    │
                          └───────────────────────────────┬───────────────────────────────┘
 image / video ─▶ Stage 1 SCENE CLASSIFY ─▶ Stage 2 ENHANCE + PYRAMIDAL TILING ─▶
   ─▶ DETECT (YOLO11) + POSE ACTOR GRAPH ─▶ VIOLATIONS ─▶ PLATE (detect+VLM OCR) ─▶
   ─▶ OFFENDER LINKING ─▶ EVIDENCE + ROUTING ─▶ STORE (DB + object store) ─▶ ANALYTICS / API / UI
        (orchestrated by a ReAct agent; RAG rule store cites the law)
```

Violation families split by **decidability**:

| Family | Examples | Decidable from | Technique |
|---|---|---|---|
| Appearance | helmet, triple-riding, seat-belt, mobile-phone use | one image | detectors / pose / segmentation / VLM |
| Geometry | stop-line | image + scene model | calibrated polygon + signal state |
| Sequence | red-light, wrong-side, illegal U-turn, illegal parking, over-speeding, jaywalking | multiple frames | tracking + motion/heading model + scene model |

**Eleven** violation types are implemented. Appearance violations are decided by
the agentic worker from a single crop; geometry/sequence violations are decided in
the producer from the track trajectory + the per-camera scene model (§10.3), using
the shared motion/heading model (§4.1) for the direction- and speed-based ones.
Wrong-side has a **second, uncorrelated path** — a VLM **orientation** tie-break
(§5.5) that catches a *stationary* vehicle facing the wrong way, which motion
alone can't. Jaywalking is the one check whose offender is a **pedestrian**, not a
vehicle.

### 1.1 End-to-end process — detailed walkthrough

Two entry points share the same specialists, RAG rules and routing; they differ
only in *who decides* and *when*.

**A) Single image (upload → agent → evidence).** Used by the UI **Analyze** panel
and `scripts/run_agent.py`.

1. **Ingest** — decode the upload to a BGR frame.
2. **Agent loop starts** (`api/agent_runner.py`). A ReAct agent is handed the
   image + the goal and a fixed toolset. It calls **one tool per step**, reasoning
   over each observation (§8).
3. **`perceive`** — scene-classify → adaptive enhance → (density-gated) tiled
   YOLO detect → pose actor graph. Now the agent knows the road users present.
4. **The agent picks checks by what it saw** (reasoning, not an `if`-ladder):
   two-wheeler → `check_helmet` (hybrid) + `check_triple_riding` (SAM 3);
   car/truck/bus → `check_seatbelt` (de-glared windshield VLM). Each appends 0..N
   `Violation`s to the shared context.
5. **`read_plates`** — detect + VLM-OCR plates, link each to its vehicle by
   containment (anti-misattribution, §6).
6. **`lookup_rule`** — RAG-retrieve the statute + penalty for each violation found.
7. **`generate_evidence`** — one record per violation; route each (§9); finalize.
   *Geometry/sequence violations are absent here by design — a single frame has no
   trajectory or calibration to decide them.*

**B) Live video (producer → queue → worker).** Used by the UI **Stream** panel.

1. **Sample frames** (`stream/source.py`) at a target fps with an empty-frame gate.
2. **Track** (`perception/tracker.py`) — ByteTrack assigns a persistent
   `track_id`; a `TrackRegistry` (`NEW→CONFIRMED→PROCESSED`) guarantees the heavy
   work runs **once per vehicle**, not per frame.
3. **Refresh the motion model** (§4.1) — append each track's centroid; update its
   heading/curvature and the **learned flow field**. *This happens before the
   monitors so they read current motion.*
4. **Run the producer monitors** (cheap, local; each emits a **concrete** job):
   - **Red-light** — ground-contact **crosses** the stop line while RED.
   - **Stop-line** — vehicle **at rest past** the line while RED (stationarity
     separates it from a red-light run-through).
   - **Wrong-side** — heading **sustained against** the reference flow, **low
     curvature** (so a U-turn/lane-change isn't mis-charged), reference =
     calibrated `travel_dir` or the **learned** flow (§5.5).
   - **Illegal U-turn** — ~180° heading **reversal** pivoting inside a `no_uturn`
     zone (§5.7); the same cue suppresses a wrong-side false positive.
   - **Illegal parking** — footprint inside a `no_parking` polygon **and**
     stationary for a dwell (separates *parked* from *queued*).
   - **Over-speeding** — avg pixels/frame → km/h via `scale_mps` + fps, over the
     posted limit (estimate → REVIEW; §5.8).
   - **Jaywalking** — a *pedestrian* on the `road_zone` away from the `crosswalk`
     for a dwell (§5.10).
5. **Enqueue appearance candidates** — every confirmed two-/four-wheeler is pushed
   as a **candidate** job (violation undecided), cropped (upward-padded for bikes
   so rider heads are in-frame; tight box for cars so the windshield is).
6. **Durable queue** (`stream/jobqueue.py`) — disk-persisted, at-least-once,
   crash-recoverable, back-pressured. Decouples the fast loop from slow analysis.
7. **Agentic workers** (`stream/job_agent.py`), autoscaled on queue lag, gated by
   budget + rate limiter:
   - **CANDIDATE** → the **full agent** (`perceive → helmet → triple → seatbelt →
     phone → orientation → plate → law`); the agent runs only the checks the
     perceived vehicle warrants. Saves **one record per violation** (clean → none).
   - **CONCRETE** (producer-decided red-light/stop-line/wrong-side/U-turn/parking)
     → a small **finalize agent** (`read_plates → lookup_rule`) reads the plate and
     cites the law for the already-known violation.
8. **Route + persist** each record (AUTO_ISSUE / REVIEW / DEFER, §9); steps and
   discovered violations **stream live** to the UI.

**Edge cases handled explicitly** (the part naive pipelines miss):

| Scenario | Naive failure | How VERDICT handles it |
|---|---|---|
| Legal **U-turn** | flagged as wrong-way (motion opposes lane) | curvature/turn-rate gate excludes turning vehicles (§5.5); reversal cue (§5.7) |
| **Stationary** wrong-way vehicle | no motion → wrong-side missed | VLM **orientation** tie-break (§5.5) |
| **Two-way** road | a single global flow vector cancels to zero | **per-cell** learned flow field (§4.1) |
| **Uncalibrated** camera | wrong-side impossible without a lane vector | learned flow consensus (REVIEW-routed, conf 0.6) |
| Vehicle **queued** at a light | charged as illegal parking | dwell + stationarity requirement (§5.6) |
| **Glare/tint** on a windshield | guesses a seat-belt either way | VLM returns `belt=null` → abstain (§5.4) |
| **Occluded** pillion | one body box → triple missed | SAM 3 head count + pose authority (§5.2) |
| Plate on a **different** vehicle | mis-attributed fine | containment linking (§6) |
| **Pedestrian** offender | vehicle-only pipelines ignore them | jaywalking on `road_zone` (§5.10) |

---

## 2. Stage 1 — Scene classification

`scene/classifier.py`. Two backends, faithful to the VEGA design (VLM primary,
heuristic fallback):

- **Heuristic (default, free):** brightness, contrast (std), and **Laplacian
  variance** (blur energy) → `CLEAN / NIGHT / HAZY / BLUR / GLARE`.
- **VLM (optional):** the reusable `VLMClient` with a scene-classifier *role*.

**Density is a separate axis** from lighting (a scene can be NIGHT *and*
congested). Congestion is decided **after** a cheap first detection pass by
**vehicle count** (`scene/tiling.py: is_congested`) — more reliable than guessing
density from raw pixels, and free.

## 3. Stage 2 — Adaptive enhancement + pyramidal tiling

`scene/enhance.py` routes by scene class:

- **HAZY** → CLAHE (contrast-limited adaptive histogram equalisation) on the L
  channel.
- **NIGHT** → gamma lift + CLAHE.
- **BLUR** → unsharp mask.
- **GLARE** → highlight-suppressing gamma.

**Pyramidal tiling** (`scene/tiling.py`): in **congested** scenes only, the frame
is split into a grid; the detector runs on the full frame **and** each tile, then
results are merged back to global coords and **NMS-deduplicated**. Tiling makes
small/distant objects relatively larger → higher recall, at ~3× detection cost —
so it is **density-gated**, never run on sparse scenes (no wasted compute).

## 4. Detection + the pose actor graph (the hard part)

**Detection** — YOLO11 via a thin `YOLODetector` wrapper that returns our own
`Detection` type, so nothing downstream depends on Ultralytics (model is
swappable). Weights load once per process.

**Actor graph** (`perception/actor_graph.py`) — turns flat detections into
*relationships* ("this person rides that motorcycle"). This association is the
single most failure-prone step, because **2-D boxes can't encode depth**: a
pedestrian standing behind a bike projects into the same image region as a
pillion sitting on it. Three layers of real signal harden it:

1. **Hip-anchored association** — a person is linked by their **hip keypoint**
   (where they sit), not their whole-body box. A pedestrian behind a bike has
   hips outside the seat region → not linked.
2. **Rideable-only** — only two-wheelers get "riders". You cannot count car
   occupants from outside, so pedestrians near a car are never charged as
   occupants.
3. **Keypoint-similarity dedup** — tightly-packed riders overlap as much as a
   duplicate detection does, so *box* overlap can't tell them apart. **Pose
   keypoints can**: a duplicate has near-identical joints; distinct riders don't.

**Honest limit:** this is materially better but still 2-D — a head whose centroid
projects onto a bike seat can slip through. The true fix needs depth or
multi-frame co-motion; until then the **abstain→review** rule is the backstop.

### 4.1 Motion + heading model — the pose behind direction checks
`perception/motion.py` (`MotionModel`, `TrackTrajectory`, `FlowField`). Direction
violations (wrong-side, U-turn) can't be read off a *box* — they need the
vehicle's **heading** (motion-derived orientation) and the **shape of its path**.
The producer refreshes one shared model per frame (so each track's geometry is
computed once, not re-derived in every monitor):

- **Per-track trajectory** — a short ring buffer of centroids exposing: smoothed
  **heading** (None when stationary — a parked car has no motion heading),
  **speed**, **path length**, **turn rate** (instantaneous curvature), and
  **reversal** (early-third vs late-third heading — the U-turn cue).
- **Learned flow field** — a coarse grid where each cell accumulates a
  speed-weighted EMA of the headings passing through it. Most vehicles obey the
  lane, so **the modal local direction *is* the legal one**. This is what lets
  wrong-side work on an **uncalibrated** camera, and — because it's *per-cell* —
  on **two-way roads**, where a single global flow vector would cancel to zero.
- **Why heading, not just displacement:** the naive "displacement opposes the lane
  vector" test mis-fires on legal U-turns and lane changes. Combining a *smoothed
  heading*, a *sustained* opposition window, and a *low-curvature* gate is what
  separates genuine wrong-way driving from a turn (§5.5, §5.7).

**The stationary case is covered too.** Heading is *motion*-derived, so a
**stationary** vehicle facing the wrong way has no heading — motion alone can't
flag it. So the worker runs an **uncorrelated** VLM **orientation** tie-break
(`violations/orientation.py`, §5.5): it reads the vehicle's *facing* direction from
appearance and compares it to the legal `travel_dir`. Two independent signals
(motion for moving offenders, appearance for stopped ones) cover both regimes —
the exact "uncorrelated verification" pattern (§13.4). A finding from orientation
alone is REVIEW-routed (it can't prove the vehicle was *driven* the wrong way).

## 5. Violations

### 5.1 Helmet — hybrid (local model ∪ VLM-per-rider)
`violations/helmet.py`. Neither detector alone is reliable:

- **Local with/without-helmet YOLO model** — fast, precise *in-distribution*,
  but **out-of-distribution-fragile** (misses unusual scenes / small heads).
- **VLM per rider** — for each rider on a two-wheeler, crop the head region and
  ask the VLM "helmet?". Generalizes far better, but depends on LLM availability.

So `check_helmet` runs **both and unions them** (deduped by box overlap) —
in-distribution recall from the model, OOD recall from the VLM. The same hybrid
runs in **both** entry points: the single-image agent and (now) the streaming
worker, which runs it per two-wheeler candidate off the frame loop (§10.3).

### 5.2 Triple riding — SAM 3 head counting + pose authority
`violations/triple.py`. Legal limit = 2 (rider + 1 pillion); 3+ is a violation.
Counting bodies fails under occlusion (a pillion directly behind merges into one
box), so we count **heads**, which stay separable:

- **SAM 3 Promptable Concept Segmentation** (`fal.ai`) — text prompt `"head"`
  returns a mask per instance; masks separate overlapping heads where boxes+NMS
  merge them.
- The endpoint returns masks but **null boxes**, so we derive each head's
  location from the **mask centroid**, rescaled to crop coords (the API upscales
  images — a real bug we fixed).
- **Filters that kill false heads:** area gating (a head is small; drop
  torso/person-sized masks) + top-of-rider-box gating + only count heads whose
  centroid lies inside a rider box (rejects background heads).
- **Decision** trusts the robust pose **body count** as the authority:
  `bodies > 2 → TRIPLE_RIDING`; a clean 2-rider bike → LEGAL even if a stray head
  leaks in; `heads ≥ 4` with `bodies = 2` → REVIEW (occlusion hint). This
  abstention is exactly the "uncorrelated cross-check" pattern.

### 5.3 Red-light / stop-line — geometry + sequence over tracks
`context/store.py`, `scene/signal.py`, `violations/signal.py`. These need
per-camera knowledge the pixels don't carry:

- **Camera Context Store** (`config/cameras/<id>.yaml`): stop-line polygon,
  signal ROI, lane/travel-direction vector (homography-ready for metric
  distances). `scripts/calibrate_camera.py` builds it interactively.
- **Signal-state reader**: HSV colour of the lit lamp in the signal ROI
  (fixed camera → light is always the same pixels).
- **Red-light** (`SignalMonitor`) = a tracked vehicle whose ground-contact point
  **crosses the stop-line** (signed cross-product sign-flip) **while the signal
  is RED**. This is why it lives in the streaming path — it needs the **track
  trajectory** (before/after positions) that tracking provides.
- **Stop-line** (`StopLineMonitor`) = a tracked vehicle that comes to **rest with
  its ground-contact point already PAST the stop-line while RED**. The "past"
  side is derived from the line + the legal `travel_dir`; **stationarity** (low
  per-frame centroid motion) is what separates this *encroachment* from a
  red-light *run-through*. They can co-occur and be issued together.
- Uncalibrated camera, unreadable signal, or single frame → **DEFER**.

### 5.4 Seat-belt — VLM through the windshield (de-glared)
`violations/seatbelt.py`. The hardest appearance violation: the occupant sits
**behind the windshield**, so glare/tint/reflection routinely hide the belt. For
each four-wheeler we crop the **cabin region** (upper half of the vehicle box),
run the **de-glare** preprocessing branch (`scene/enhance.py: GLARE`), and ask
the VLM whether a diagonal **sash** crosses the driver's torso. The VLM returns
`belt=null` on glare/darkness → we **abstain** (no violation). A confirmed
"no belt" is flagged at a deliberately **modest confidence** so it routes to
**REVIEW**, not an automatic fine — precision into AUTO_ISSUE.

### 5.5 Wrong-side — heading vs the (learned) flow (GEOMETRY + SEQUENCE)
`violations/direction.py` (`DirectionMonitor`), over the shared motion model
(§4.1). Direction is **motion + pose, not appearance** — and a naive "motion
opposes the lane vector" test is a **false-positive magnet**: a vehicle doing a
legal U-turn or a wide lane change momentarily moves against the flow. So three
signals must agree before we charge wrong-side:

1. **Heading** (smoothed over a window) opposes the **reference direction**
   (`cos < −0.6`). The reference is the camera's calibrated `travel_dir` if set,
   otherwise the **learned local flow** (§4.1) — so it works uncalibrated and on
   two-way roads.
2. **Sustained** — the opposition holds for `confirm` consecutive frames over a
   minimum **path length** (a brief blip can't trigger it).
3. **Roughly straight** — the instantaneous **turn rate** is low. A *turning*
   vehicle (high curvature) is excluded, which is exactly what stops a legal
   **U-turn** being mis-charged as wrong-way.

Confidence is **0.85 when the lane is calibrated** (auto-issuable with a plate)
but **0.6 when it rests on the learned flow** → REVIEW, not an automatic fine.
No reference (uncalibrated *and* flow not yet learned) → **DEFER**.

**Static tie-break (`violations/orientation.py`).** A *stopped* vehicle facing the
wrong way has no motion heading, so the above is blind to it. The worker therefore
runs a VLM **orientation** check — it reads the vehicle's *facing* direction from
appearance and flags `WRONG_SIDE` (REVIEW conf 0.6) when it opposes `travel_dir`.
Appearance and motion are **uncorrelated** signals, so together they cover the
moving *and* the stationary offender (the VLM abstains on `facing=unclear`).

### 5.6 Illegal parking — stationary dwell in a no-parking zone (GEOMETRY + SEQUENCE)
`violations/parking.py` (`ParkingMonitor`). Two independent conditions: the
vehicle's ground footprint sits inside the **no-parking polygon** (`point_in_poly`)
**and** it is **stationary over time** — its centroid barely moves for
`dwell_frames` consecutive frames. The dwell requirement is what distinguishes
*parked* from *queued in traffic* (a queued vehicle moves on and never accrues
the dwell). No zone polygon for the camera → **DEFER**.

### 5.7 Illegal U-turn — heading reversal in a no-U-turn zone (GEOMETRY + SEQUENCE)
`violations/direction.py` (`UTurnMonitor`). A U-turn is a **maneuver, not a
pose**: it's a ~180° **reversal** of heading over a short arc. We read the
`reversal` angle from the motion model (§4.1) — the angle between the track's
heading over the **first third** vs the **last third** of its recent trajectory
(first/last third, not halves, so a true U-turn reads ~180° rather than the ~90°
the two chords of a semicircle would give). A reversal ≥ ~126° whose pivot falls
inside the camera's **`no_uturn`** polygon → `ILLEGAL_UTURN`. Outside a defined
no-U-turn zone a U-turn is legal, so we **DEFER** — but the same reversal cue also
**suppresses wrong-side false positives** (§5.5), so a legal U-turn is charged as
neither.

### 5.8 Over-speeding — calibrated speed from the motion model (SEQUENCE)
`violations/speed.py` (`SpeedMonitor`). Reuses the shared motion model's per-track
**path length**: average pixels/frame over a window → km/h via the camera's
`scale_mps` (metres per pixel at a measurement band) and the sampling `fps`. A
finding above `speed_limit_kmh + margin` is flagged with the **measured speed in
the note**. Because **monocular speed from a fixed camera is an estimate**
(perspective foreshortening, frame timing), it's deliberately **REVIEW-routed**
(conf 0.65) — a human confirms against the recorded value; radar/LiDAR or a
two-line time-over-distance gate is the clean upgrade to auto-issue. No
`scale_mps`/`speed_limit_kmh` → **DEFER**.

### 5.9 Mobile-phone use — VLM on the driver/rider (appearance)
`violations/phone.py`. Same spirit as seat-belt: crop the **driver** (four-wheeler
cabin) or each **rider** (two-wheeler upper body) and ask the VLM whether a phone
is held to the ear / in front of the face. It's an easily-confused cue (a hand
near the head, a sun-visor), so the VLM returns `phone=null` on anything unclear →
**abstain**, and a confirmed yes is REVIEW-routed (conf 0.6). Runs in both the
single-image agent and the streaming worker's candidate agent.

### 5.10 Jaywalking — pedestrian on the carriageway (SEQUENCE)
`violations/pedestrian.py` (`JaywalkMonitor`). The only check whose offender is a
**person**, not a vehicle. A tracked pedestrian whose ground-contact point sits
inside the **`road_zone`** polygon but NOT inside the **`crosswalk`**, for a few
consecutive frames (a dwell, to reject a single noisy frame), is flagged. It's a
**safety signal** more than a fine, so it's REVIEW-routed (conf 0.6). No
`road_zone` → **DEFER**.

## 6. License plate recognition + offender linking
`perception/plate.py`, `pipeline/linking.py`:

- **Plate detector** (fine-tuned YOLO11) localizes the plate (free, local,
  gives boxes).
- **VLM OCR** reads the characters — far better than classical OCR (EasyOCR)
  on varied/angled/foreign plates; small crops are upscaled first. Low
  confidence / unreadable → blank → routes to REVIEW (never fabricate a number).
- **Offender linking** by **containment** (`io_min`): a plate belongs to the
  vehicle whose box best contains it. A plate that overlaps no vehicle stays
  unlinked — so a violation can only ever be charged to a plate physically on the
  offending vehicle (anti-misattribution).

## 7. RAG rule retrieval (law citation)
`rules/retriever.py` + `data/rules/*.md`. A detailed markdown knowledge base
(one file per violation: legal sections, penalties, exemptions, *and* CV
detection criteria) is chunked by section, embedded with a sentence-transformer
(`all-MiniLM-L6-v2`), and retrieved by cosine similarity — an in-memory **vector
store**. Exposed as the agent's `lookup_rule` tool, with a keyword fallback if
embeddings are unavailable.

## 8. Agentic orchestration (ReAct)
`agent/`. A **ReAct loop** (Thought → Action → Observation) drives the tools
(`perceive`, `check_helmet`, `check_triple_riding`, `check_seatbelt`,
`check_phone_use`, `check_orientation`, `read_plates`, `lookup_rule`,
`generate_evidence`). The agent **decides which checks the scene warrants** —
helmet + triple for a two-wheeler, seat-belt for a four-wheeler, phone use for any
driver/rider — so the control flow is reasoning, not an `if`-ladder, and adding a
violation type = adding a tool. `run_iter()` is a generator that **yields one
event per step**, enabling live streaming (§11).

### 8.1 Where every check is bound (both paths)
The same tools back **both** entry points — they're constructed over shared,
loaded-once models, so nothing is re-loaded per request:

| Violation | Family | Single-image (`api/agent_runner.py`) | Real-time (`stream/`) |
|---|---|---|---|
| Helmet | appearance | ✅ `check_helmet` | ✅ candidate → `check_helmet` |
| Triple-riding | appearance | ✅ `check_triple_riding` | ✅ candidate → `check_triple_riding` |
| Seat-belt | appearance | ✅ `check_seatbelt` | ✅ candidate → `check_seatbelt` |
| Mobile-phone use | appearance | ✅ `check_phone_use` | ✅ candidate → `check_phone_use` |
| Red-light | sequence | — (needs trajectory) | ✅ producer `SignalMonitor` → concrete |
| Stop-line | geometry | — (needs calibration) | ✅ producer `StopLineMonitor` → concrete |
| Wrong-side (moving) | sequence | — (needs motion) | ✅ producer `DirectionMonitor` → concrete |
| Wrong-side (stopped) | appearance | — (needs camera dir) | ✅ candidate → `check_orientation` |
| Illegal U-turn | sequence | — (needs motion) | ✅ producer `UTurnMonitor` → concrete |
| Illegal parking | sequence | — (needs dwell) | ✅ producer `ParkingMonitor` → concrete |
| Over-speeding | sequence | — (needs scale + fps) | ✅ producer `SpeedMonitor` → concrete |
| Jaywalking | sequence | — (needs road zone) | ✅ producer `JaywalkMonitor` → concrete |

- **Appearance** checks are bound to the agent in *both* paths (single-image agent
  + the streaming worker's CANDIDATE agent).
- **Geometry/sequence** checks are decided by the **producer monitors** (they need
  a track trajectory or calibration that a single uploaded image can't carry) and
  then handed to the streaming worker's **CONCRETE agent** (`read_plates +
  lookup_rule`) to read the plate and cite the law. They're intentionally absent
  from the single-image path — undecidable there, not unbound.
- The CLI `scripts/run_agent.py` runs the **same** full single-image toolset.

## 9. Evidence + routing
`pipeline/evidence.py`. Each offender becomes an `EvidenceRecord`: cropped
evidence image + metadata (camera, timestamp, vehicle, plate, violation,
reasoning) + a **route**:

- **AUTO_ISSUE** — confident violation **and** a readable plate.
- **REVIEW** — anything uncertain (low conf, no/unreadable plate, counter
  disagreement).
- **DEFER** — geometry/sequence violation that can't be decided (uncalibrated /
  single frame).

This routing is where every design choice cashes out: *missed ≠ wrong*.

## 10. Real-time video pipeline

### 10.1 Ingestion + sampling
`stream/source.py` — one `FrameSource` for video / RTSP / webcam / image folder,
**sampled** to a target fps, with a cheap empty-frame gate.

### 10.2 Tracking + per-track dedup — the cost multiplier
`perception/tracker.py` — **ByteTrack** gives each vehicle a persistent
`track_id`. A `TrackRegistry` state machine (`NEW → CONFIRMED → PROCESSED`)
ensures the expensive work runs **once per vehicle, not per frame**. Measured:
407 frames / 186 tracks → **162 escalations** instead of ~6,000. Tracking is what
makes per-offender agentic analysis affordable, and it's the prerequisite for
red-light (trajectory).

### 10.3 Fast path / slow path
The frame loop (track + refresh the **motion/heading model** §4.1 + the
**geometry/sequence monitors**) is **cheap and local**. It decides the violations
that need the **track trajectory + scene model** right there and emits them as
**concrete jobs** — `red-light` (`SignalMonitor`), `stop-line` (`StopLineMonitor`),
`wrong-side` (`DirectionMonitor`), `illegal U-turn` (`UTurnMonitor`),
`illegal-parking` (`ParkingMonitor`), `over-speeding` (`SpeedMonitor`) and
`jaywalking` (`JaywalkMonitor`). Confirmed **vehicles (two- *and* four-wheelers)
are pushed as candidates** (violation undecided). The **expensive, agentic work
runs in worker threads**: each candidate gets the **full agent** — `perceive →
helmet (hybrid local ∪ VLM) → triple riding (SAM 3) → seat-belt (VLM) → phone use
(VLM) → orientation (VLM) → plate → law` — on its crop, so the **appearance**
checks that need the VLM run
off the frame loop, **paced by the queue** (one offender at a time), and the loop
never blocks on the API. Why split it this way: red-light / wrong-side / U-turn /
parking are **sequence** violations and stop-line is **geometry** — all need the
trajectory or scene model only the producer has; helmet / triple / seat-belt are
**appearance** violations decidable from a single crop, so they move to the worker,
where the cost is bounded by the budget + autoscaler. The direction monitors all
read the **one shared `MotionModel`**, so each track's heading/curvature/flow is
computed once per frame, not five times. The agent **picks the checks by vehicle
type** (helmet+triple for two-wheelers, seat-belt for four-wheelers) — reasoning,
not an `if`-ladder. Measured earlier with the lighter plate-only worker: producer
finished in 8 s while the slow path took 168 s in the background; the full-agent
worker is heavier per offender but is exactly what the queue exists to absorb.

### 10.4 Durable job queue — Kafka's guarantees, implemented locally
`stream/jobqueue.py` (`DurableJobQueue`). Single-node, but provides:

- **Durability + crash recovery** — jobs persisted to disk before enqueue;
  unacked jobs reload on restart (verified: killed process recovered 15 jobs).
- **At-least-once + commit** — `ack()` only after the record is written.
- **Idempotency** — committed keys persist (`processed.log`); the same offender
  is never re-issued.
- **Backpressure** — bounded queue with `block | drop` + a `shed` metric
  (verified shedding under a full queue, never stalling).
- **Retries → dead-letter** — failed jobs retried, then moved to `dead/`.

*Not* emulated (these genuinely need a distributed log): cross-machine
partitioned ordering, multi-consumer fan-out. Those are a one-component swap
(Kafka) with call sites unchanged.

### 10.5 Rate limiting, budget, autoscaling
`common/ratelimit.py`, `stream/monitor.py`:

- **Token-bucket** rate limiter paces paid API calls (prevents 429s).
- **Budget** caps total agent calls per run (hard cost ceiling; `0` = no agent).
- **Autoscaler** — a feedback controller on **queue lag**: scale workers up when
  `lag > target`, down at `lag = 0`, bounded `[min,max]`, with hysteresis to
  avoid flapping (verified scaling up under a backlog, down when drained). This
  is exactly a Kubernetes-HPA-on-consumer-lag, in miniature.
- **Metrics** — `snapshot()` + a stdlib Prometheus `/metrics` and `/health`
  endpoint (no deps).

### 10.6 Per-offender agentic analysis (live)
`stream/job_agent.py` — a `JobAnalyzer` builds the right ReAct agent per job over
shared (loaded-once) models:

- **Candidate** (two- or four-wheeler) → the **full agent** (`perceive →
  check_helmet → check_triple_riding → check_seatbelt → read_plates →
  lookup_rule`). It may find 0, 1, or several violations; we save **one evidence
  record per violation** (a clean vehicle yields none). The agent **decides which
  checks the scene warrants** — helmet + triple for two-wheelers, seat-belt for
  four-wheelers — same reasoning-not-`if`-ladder control flow as the single-image
  path.
- **Concrete** (red-light) → a small finalize agent (`read_plates → lookup_rule`)
  for the already-decided violation.

Reasoning is captured and **persisted** (the `reasoning` column). The agent is
gated by the **budget + rate limiter** (with no budget, only the producer's
concrete decisions are recorded). The `StreamManager` reuses the single-image
`Analyzer`'s models and publishes the **in-progress offender + steps** so the UI
shows one offender at a time with its reasoning streaming live.

## 11. Two streaming mechanisms (UI)
- **Single-image (push):** the agent generator → FastAPI `StreamingResponse`
  (**NDJSON**, flushed per event) → frontend `fetch().body.getReader()` parses
  lines live. Chosen over SSE because it allows **POST + file upload**.
- **Video (poll):** a long-lived background job; the UI polls `/stream/status`,
  `/stream/current`, `/stream/results`. Polling fits a server-side job with many
  evolving values.

The flushed chunks are **fire-and-forget**; the agent's memory lives server-side
in `ctx` + the prompt `history`, and the durable copy is the DB.

## 12. Storage, API, frontend
- **Storage** (`pipeline/store.py`): **SQLite** (indexed, SQL-queryable) +
  filesystem **object store** — Postgres/S3-swappable by changing the connection
  and the `ObjectStore` impl; call sites unchanged.
- **API** (`api/`): FastAPI — `/analyze` (+ `/analyze/stream`), `/violations`,
  `/violations/summary`, `/evidence/{id}/image`, `/review/{id}`,
  `/stream/{start,upload,status,current,results,stop}`.
- **Frontend** (`frontend/`, React + Vite + Recharts): **Analyze** (live agent
  reasoning + annotated result), **Stream** (controls, progress, live
  now-processing panel + analyzed-offenders feed), **Dashboard** (KPIs + charts).

## 13. Design invariants (the research-level spine)
1. **Abstain, don't guess** — every stage can emit `UNCERTAIN` → REVIEW/DEFER.
2. **Recall via OR, precision via AND** — union detectors for recall; require
   agreement (counter + geometry / cross-model) before AUTO_ISSUE.
3. **Specialists detect & measure; the VLM reasons** — counting, localization,
   OCR, geometry are deterministic/specialized; the LLM orchestrates and judges.
4. **Uncorrelated verification** — the checker's errors must be independent of
   the generator's (geometry re-check, different model, pose vs heads).
5. **Missed ≠ wrong** — optimize recall into REVIEW, precision into AUTO_ISSUE.
6. **No silent caps** — load-shedding/budget limits are logged (`shed`, budget).

## 14. Honest limitations
- **2-D depth ambiguity** in association (mitigated by pose; truly fixed only by
  depth/multi-frame).
- **OOD model fragility** (mitigated by VLM hybrids; truly fixed by fine-tuning
  on local data).
- **LLM dependency** — the agent needs a working VLM; free-tier limits make it
  flaky. Rate-limit/budget/queue contain cost but not availability.
- **Single-node** queue/DB — production needs Kafka + Postgres + S3 + k8s
  autoscaling (the interfaces are already shaped for the swap).

## 15. Tech stack
YOLO11 + ByteTrack (Ultralytics) · SAM 3 (fal.ai) · VLM via OpenRouter ·
sentence-transformers (RAG) · OpenCV · FastAPI + Uvicorn · SQLite · React + Vite
+ Recharts · PyTorch (CUDA).

## 16. Evaluation
Per the problem statement: Accuracy / Precision / Recall / F1 / mAP for detection
and per-violation classification; latency & throughput for the streaming path
(frames/s, escalations/s, queue lag, autoscale behavior). The routing design
means the operative metric is **precision on AUTO_ISSUE** (never fine the
innocent) with **recall captured into REVIEW**.
