"""Streaming PRODUCER: cheap local work per frame, enqueue jobs for offenders.

Per frame (fast, local/GPU): track, refresh the shared `MotionModel` (per-track
heading/curvature + a learned flow field), then run the GEOMETRY/SEQUENCE monitors
that need the trajectory + per-camera scene model — red-light (`SignalMonitor`),
stop-line (`StopLineMonitor`), wrong-side (`DirectionMonitor`, heading vs flow),
illegal U-turn (`UTurnMonitor`, ~180deg reversal in a no-U-turn zone) and illegal
parking (`ParkingMonitor`). Each is decided here and emitted as a CONCRETE Job.

Confirmed vehicles (two- AND four-wheelers) are emitted as CANDIDATE jobs
(violation undecided): the APPEARANCE checks that need the VLM/agent — hybrid
helmet + triple riding (two-wheelers), seat-belt (four-wheelers) — are deferred
to the worker pool (see stream/job_agent.py), paced by the queue, so this loop
never blocks on the API.

`enqueue_candidates` toggles the appearance path:
  - True  -> emit vehicle CANDIDATES (the agentic worker runs the full
             perceive -> helmet -> triple -> seat-belt -> plate -> law agent,
             picking checks by vehicle type).
  - False -> legacy local-helmet path (a `helmet_checker` runs in-loop and emits
             concrete HELMET jobs) for the cheap simple-worker demo.
"""

from tva.common.schemas import Violation
from tva.context import store
from tva.perception.motion import MotionModel
from tva.perception.tracker import Tracker, TrackRegistry
from tva.pipeline.evidence import crop_box, crop_candidate
from tva.scene.signal import read_signal
from tva.stream.jobqueue import Job
from tva.violations.direction import DirectionMonitor, UTurnMonitor
from tva.violations.parking import ParkingMonitor
from tva.violations.pedestrian import JaywalkMonitor
from tva.violations.signal import SignalMonitor, StopLineMonitor
from tva.violations.speed import SpeedMonitor

TWO_WHEELERS = {"motorcycle", "bicycle"}
FOUR_WHEELERS = {"car", "truck", "bus"}
# vehicles whose APPEARANCE violations (helmet/triple for two-wheelers,
# seat-belt for four-wheelers) the agentic worker decides from a single crop
CANDIDATE_CLASSES = TWO_WHEELERS | FOUR_WHEELERS


class StreamPipeline:
    def __init__(self, camera, jobq, conf=0.35, assume_red=False,
                 helmet_checker=None, enqueue_candidates=False, max_jobs=None,
                 fps=10):
        self.camera = camera
        self.jobq = jobq
        self.ctx = store.load(camera)
        self.tracker = Tracker(conf=conf)
        self.registry = TrackRegistry()
        self.motion = MotionModel()                   # shared heading/curvature/flow
        self.signal = SignalMonitor(self.ctx)         # red-light (crossing on RED)
        self.stopline = StopLineMonitor(self.ctx)     # stop-line (encroach + halt)
        self.direction = DirectionMonitor(self.ctx, self.motion)  # wrong-side
        self.uturn = UTurnMonitor(self.ctx, self.motion)          # illegal U-turn
        self.parking = ParkingMonitor(self.ctx)       # illegal parking (dwell in zone)
        self.speed = SpeedMonitor(self.ctx, self.motion, fps)     # over-speeding
        self.jaywalk = JaywalkMonitor(self.ctx)       # pedestrian on carriageway
        self.helmet = helmet_checker
        self.enqueue_candidates = enqueue_candidates
        self.assume_red = assume_red
        self.max_jobs = max_jobs
        self.enqueued = 0

    def capped(self):
        return self.max_jobs is not None and self.enqueued >= self.max_jobs

    def _put(self, crop, violation, track_id, ts):
        if self.capped():
            return
        self.enqueued += 1
        self.jobq.put(Job(crop=crop, violation=violation, camera_id=self.camera,
                          timestamp=ts, seq=self.enqueued, track_id=track_id))

    def _emit(self, frame, violation, track_id, ts):
        # a concrete, already-decided violation (red-light); crop around its box
        self._put(crop_box(frame, violation), violation, track_id, ts)

    def _emit_candidate(self, frame, det, ts):
        # a vehicle to analyse later; violation undecided -> the worker's agent
        # decides. Two-wheelers need an upward-padded crop (rider heads sit above
        # the bike box); four-wheelers just need their own box (the windshield is
        # inside it).
        if det.cls_name in TWO_WHEELERS:
            crop = crop_candidate(frame, det)
        else:
            crop = crop_box(frame, det, pad=0.12)
        self._put(crop, None, det.track_id, ts)

    def process(self, frame, ts):
        dets = self.tracker.update(frame)
        h, w = frame.shape[:2]
        self.motion.update(dets, (w, h))     # refresh trajectories + flow field first

        # geometry + sequence violations over track trajectories (concrete jobs):
        # red-light + stop-line need the signal state; the rest read motion/heading.
        state = "RED" if self.assume_red else read_signal(frame, self.ctx.signal_roi)
        for v, tid in self.signal.update(dets, state):
            self._emit(frame, v, tid, ts)
        for v, tid in self.stopline.update(dets, state):
            self._emit(frame, v, tid, ts)
        for v, tid in self.direction.update(dets):       # wrong-side (heading vs flow)
            self._emit(frame, v, tid, ts)
        for v, tid in self.uturn.update(dets):            # illegal U-turn (reversal)
            self._emit(frame, v, tid, ts)
        for v, tid in self.parking.update(dets):
            self._emit(frame, v, tid, ts)
        for v, tid in self.speed.update(dets):            # over-speeding (calibrated)
            self._emit(frame, v, tid, ts)
        for v, tid in self.jaywalk.update(dets):          # pedestrian on carriageway
            self._emit(frame, v, tid, ts)

        # appearance: handle each confirmed vehicle once per track. Two-wheelers
        # (helmet/triple) and four-wheelers (seat-belt) both go to the agent.
        self.registry.update([d.track_id for d in dets])
        confirmed = set(self.registry.to_process())
        for d in dets:
            if d.track_id not in confirmed:
                continue
            if self.enqueue_candidates and d.cls_name in CANDIDATE_CLASSES:
                # defer the appearance checks to the agentic worker
                self._emit_candidate(frame, d, ts)
                self.registry.mark_processed(d.track_id)
            elif self.helmet and d.cls_name in TWO_WHEELERS:
                # legacy: cheap local helmet model in-loop -> concrete job
                _, viols = self.helmet.check(frame[d.y1:d.y2, d.x1:d.x2])
                if viols:
                    self._emit(frame, Violation(
                        type="HELMET", confidence=viols[0].confidence,
                        x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                        note=f"track #{d.track_id} (motorcycle) no helmet"),
                        d.track_id, ts)
                self.registry.mark_processed(d.track_id)

        return dets, state
