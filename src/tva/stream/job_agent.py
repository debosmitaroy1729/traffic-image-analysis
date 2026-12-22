"""Agentic job worker: each offender from the queue is analysed by a ReAct agent,
with its reasoning captured. Optional callbacks let the StreamManager publish the
in-progress offender + steps live to the UI.

Two kinds of job land here:

  - CANDIDATE (``violation is None``) — a confirmed two-wheeler the producer
    flagged. The worker runs the FULL agent on its crop:
    ``perceive -> check_helmet (hybrid local ∪ VLM) -> check_triple_riding
    (SAM 3) -> read_plates -> lookup_rule``. This is where the heavy appearance
    checks live now: off the frame loop, paced by the queue, one offender at a
    time. The agent may find 0, 1, or several violations; we save a record per
    violation found (a clean two-wheeler yields nothing).

  - CONCRETE (``violation`` set, e.g. RED_LIGHT) — a sequence violation already
    decided from the track trajectory in the producer. It can't be re-derived
    from a single crop, so the agent just reads the plate and cites the law.

The agent is gated by the call budget (``budget.take()``) and rate limiter, so
the expensive work is bounded; with no budget, only the producer's concrete
decisions are recorded (candidates need the agent, so they produce nothing).
"""

import json
import queue

from tva.agent.react import ReActAgent
from tva.agent.tools import (CheckHelmet, CheckOrientation, CheckPhone,
                             CheckSeatbelt, CheckTripleRiding, Context, LookupRule,
                             Perceive, ReadPlates)
from tva.models.vlm import VLMClient
from tva.violations.helmet import HELMET_ROLE
from tva.violations.orientation import ORIENTATION_ROLE
from tva.violations.phone import PHONE_ROLE
from tva.violations.seatbelt import SEATBELT_ROLE

# Concrete-violation finalisation (the violation is already known).
FINALIZE_ROLE = ("You are finalising ONE detected traffic violation, given a "
                 "cropped image of the offending vehicle and the violation type. "
                 "Steps: call read_plates ONCE (if the plate is unreadable, accept "
                 "that and move on), then call lookup_rule ONCE for the violation "
                 "type, then finalize. Never call the same tool twice. Be brief.")

# Candidate analysis (a vehicle crop; the agent decides what's wrong).
CANDIDATE_ROLE = ("You are analysing ONE vehicle and any rider(s)/occupant(s) from "
                  "a cropped traffic image. Call perceive FIRST. Then: if a "
                  "motorcycle/bicycle was perceived, call check_helmet and "
                  "check_triple_riding; if a car/truck/bus was perceived, call "
                  "check_seatbelt. For any vehicle, call check_phone_use, and call "
                  "check_orientation to catch a stopped vehicle facing the wrong "
                  "way. Then read_plates, then lookup_rule for any violation you "
                  "found, then finalize. Call each tool at most once; if perceive "
                  "finds no vehicle, just finalize. Be brief.")
CANDIDATE_GOAL = ("This crop shows a vehicle flagged for analysis. Detect the road "
                  "users, check the relevant appearance violations (helmet + triple "
                  "riding for two-wheelers; seat-belt for cars; phone use and "
                  "wrong-way facing for any vehicle), read the plate, and cite the "
                  "law for any violation found.")


def _compact(ev):
    if ev["type"] == "step":
        return {"thought": ev["thought"], "action": ev["action"]}
    if ev["type"] == "observation":
        return {"obs": ev["observation"]}
    if ev["type"] == "finalize":
        return {"final": ev["result"]}
    return None


def _finalize_goal(violation):
    return (f"A {violation.type} violation was detected on this vehicle. "
            "Read its plate and cite the applicable law.")


class JobAnalyzer:
    """Builds the right ReAct agent per job over a shared set of (heavy) models.

    Constructed once per worker thread; the models are loaded once and reused
    across jobs. ``plate is None`` means there's no VLM budget — ``can_run`` is
    then False and the worker skips the agent entirely.
    """

    def __init__(self, detector, pose, helmet, sam, plate, rules, travel_dir=None):
        self.detector = detector        # YOLO vehicle/person detector (perceive)
        self.pose = pose                # pose estimator (actor graph)
        self.helmet = helmet            # local with/without-helmet model
        self.sam = sam                  # SAM 3 head counter (triple riding)
        self.plate = plate              # PlateReader, or None when budget == 0
        self.rules = rules              # RAG rule store (shared, read-only)
        self.travel_dir = travel_dir    # camera legal direction (for orientation)
        # per-rider/occupant VLM arms (robust on OOD scenes); only built when the
        # agent will actually run (plate is not None == there is VLM budget)
        on = plate is not None
        self.helmet_vlm = VLMClient(role=HELMET_ROLE) if on else None
        self.seatbelt_vlm = VLMClient(role=SEATBELT_ROLE) if on else None
        self.phone_vlm = VLMClient(role=PHONE_ROLE) if on else None
        self.orient_vlm = VLMClient(role=ORIENTATION_ROLE) if on else None

    @property
    def can_run(self):
        return self.plate is not None

    def _full_tools(self):
        return [Perceive(self.detector, self.pose),
                CheckHelmet(self.helmet, self.helmet_vlm),
                CheckTripleRiding(self.sam),
                CheckSeatbelt(self.seatbelt_vlm),
                CheckPhone(self.phone_vlm),
                CheckOrientation(self.orient_vlm, self.travel_dir),
                ReadPlates(self.plate),
                LookupRule(self.rules)]

    def _finalize_tools(self):
        return [ReadPlates(self.plate), LookupRule(self.rules)]

    def analyze(self, job, on_step=None, on_found=None):
        """Run the agent on one job; return (steps, plate, pconf, laws, violations).

        ``on_found(types)`` fires whenever the running violation list grows, so
        the UI can show the discovered violations live (not just at the end)."""
        ctx = Context(image=job.crop, camera_id=job.camera_id,
                      timestamp=job.timestamp)
        if job.violation is not None:                  # CONCRETE (e.g. red-light)
            ctx.violations = [job.violation]
            role, goal = FINALIZE_ROLE, _finalize_goal(job.violation)
            tools, max_steps = self._finalize_tools(), 4
        else:                                          # CANDIDATE (two-wheeler)
            role, goal = CANDIDATE_ROLE, CANDIDATE_GOAL
            tools, max_steps = self._full_tools(), 8

        agent = ReActAgent(vlm=VLMClient(role=role), tools=tools,
                           max_steps=max_steps, verbose=False)
        steps, seen = [], 0
        for ev in agent.run_iter(ctx, goal):
            s = _compact(ev)
            if s:
                steps.append(s)
                if on_step:
                    on_step(s)
            if on_found and len(ctx.violations) > seen:   # surface findings live
                seen = len(ctx.violations)
                on_found([v.type for v in ctx.violations])

        # one vehicle per crop, so the best-read plate applies to all its
        # violations; pick the highest-confidence read (stray detections aside)
        best = max(ctx.plates, key=lambda p: p.conf, default=None)
        plate = best.text if best else ""
        pconf = best.conf if best else 0.0
        return steps, plate, pconf, ctx.laws, ctx.violations


def _save_all(store, job, violations, plate, pconf, reasoning, records):
    """Persist a record per violation (a candidate can yield helmet AND triple);
    return the list of routes."""
    base = (f"{job.camera_id}_"
            f"{job.timestamp.replace(':', '').replace(' ', '_')}_{job.seq}")
    routes = []
    for i, v in enumerate(violations, 1):
        rec_id = base if i == 1 else f"{base}_{i}"
        route = store.save(job.crop, v, job.camera_id, job.timestamp, rec_id,
                           plate, pconf, reasoning)
        records.append({"id": rec_id, "plate": plate, "route": route})
        routes.append(route)
    return routes


def _top_route(routes):
    if "AUTO_ISSUE" in routes:
        return "AUTO_ISSUE"
    return "REVIEW" if routes else ""


def agent_worker_loop(jobq, make_analyzer, limiter, budget, store, records,
                      stop_event=None, on_start=None, on_step=None, on_found=None,
                      on_done=None):
    analyzer = make_analyzer()
    while True:
        if stop_event is not None and stop_event.is_set():
            return
        try:
            job = jobq.get(timeout=0.5 if stop_event is not None else None)
        except queue.Empty:
            continue
        if job is None:                          # shutdown sentinel
            jobq.task_done()
            return
        try:
            violations, plate, pconf, reasoning = [], "", 0.0, ""
            if analyzer.can_run and budget.take():
                if on_start:
                    on_start(job)
                limiter.acquire()
                try:
                    steps, plate, pconf, laws, found = analyzer.analyze(
                        job, on_step, on_found)
                    reasoning = json.dumps({"steps": steps, "laws": laws})
                    # candidate -> whatever the agent found; concrete -> the
                    # producer's known violation (now enriched with plate + law)
                    violations = found if job.violation is None else [job.violation]
                except Exception as e:           # agent/VLM down -> abstain
                    reasoning = json.dumps({"error": str(e)})
                    violations = [] if job.violation is None else [job.violation]
            else:
                # no agent budget: keep the producer's concrete decision;
                # candidates have nothing decidable without the agent
                violations = [] if job.violation is None else [job.violation]

            routes = _save_all(store, job, violations, plate, pconf, reasoning,
                               records)
            if on_done:
                on_done(_top_route(routes), plate, [v.type for v in violations])
            jobq.ack(job)                        # commit only on success
        except Exception:
            jobq.fail(job)                       # retry, then dead-letter
        finally:
            jobq.task_done()
