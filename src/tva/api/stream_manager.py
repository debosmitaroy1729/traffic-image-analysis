"""Runs the streaming pipeline (producer + autoscaled workers) in background
threads for the API, writing to the same EvidenceStore the API serves.

One active stream at a time. status() exposes the live monitor snapshot so the
frontend can show lag / processed / workers / autoscale events.
"""

import base64
import shutil
import threading
import time
from datetime import datetime

import cv2

from tva.api.service import Analyzer
from tva.common.ratelimit import Budget, TokenBucket
from tva.context import store as camstore
from tva.models.sam3 import SAM3Counter
from tva.rules.retriever import RuleStore
from tva.stream import monitor
from tva.stream.job_agent import JobAnalyzer, agent_worker_loop
from tva.stream.jobqueue import DurableJobQueue
from tva.stream.pipeline import StreamPipeline
from tva.stream.source import FrameSource


class StreamManager:
    def __init__(self, store, analyzer=None, conf=0.35):
        self.store = store
        self.conf = conf
        # reuse the single-image Analyzer's already-loaded models (detector,
        # pose, helmet, plate) so the worker's full agent doesn't re-load them
        self.analyzer = analyzer or Analyzer(store=store, conf=conf)
        self.sam = SAM3Counter()           # SAM 3 head counter (API-based), shared
        self.rules = RuleStore()           # shared across workers (read-only)
        self._lock = threading.Lock()
        self._cur_lock = threading.Lock()
        self.current = None                # the offender being analyzed right now
        self._reset()

    def _reset(self):
        self.running = False
        self.source = None
        self.jobq = None
        self.budget = None
        self.autoscaler = None
        self.t0 = None
        self.records = []
        self.max_jobs = 0
        self.current = None
        self._stop = threading.Event()

    # ---- live "now processing" hooks (called from worker threads) ----
    def _b64(self, crop):
        ok, buf = cv2.imencode(".jpg", crop)
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    def _on_start(self, job):
        v = job.violation       # None for a vehicle candidate (the agent decides)
        with self._cur_lock:
            self.current = {"type": v.type if v else "VEHICLE",
                            "note": v.note if v else "candidate — running full agent",
                            "image": self._b64(job.crop), "steps": [],
                            "violations": [v.type] if v else [],
                            "done": False, "plate": "", "route": ""}

    def _on_step(self, s):
        with self._cur_lock:
            if self.current:
                self.current["steps"].append(s)

    def _on_found(self, types):
        # the agent just found a violation on this offender -> show it live
        with self._cur_lock:
            if self.current:
                self.current["violations"] = types

    def _on_done(self, route, plate, types=None):
        with self._cur_lock:
            if self.current:
                self.current.update(done=True, route=route, plate=plate)
                if types is not None:
                    self.current["violations"] = types

    def start(self, source, camera="traffic", assume_red=True, fps=10,
              max_jobs=20, rate=3, budget=0, min_workers=1, max_workers=1,
              target_lag=8):
        with self._lock:
            if self.running:
                return {"error": "a stream is already running"}
            self._reset()
            self.running = True
            self.source = source
            self.max_jobs = max_jobs
            # fresh queue per job: cross-job idempotency would skip a re-run of
            # the same video (same track ids). Per-job durability is what we want.
            shutil.rmtree("outputs/queue", ignore_errors=True)
            self.jobq = DurableJobQueue(qdir="outputs/queue", on_full="block")
            self.budget = Budget(max_calls=budget)
            limiter = TokenBucket(rate=rate)

            cam_dir = camstore.load(camera).travel_dir   # for static-orientation

            def make_analyzer():
                # build the per-worker agent over the shared models; no plate
                # reader when there's no VLM budget -> the agent is skipped
                a = self.analyzer
                return JobAnalyzer(
                    detector=a.detector, pose=a.pose, helmet=a.helmet, sam=self.sam,
                    plate=a.plate if budget else None, rules=self.rules,
                    travel_dir=cam_dir)

            def spawn(stop):
                # agentic worker: per-offender ReAct analysis. Candidates get the
                # FULL agent (perceive -> helmet -> triple -> plate -> law);
                # concrete jobs (red-light) get plate + law. Steps stream to the UI.
                t = threading.Thread(target=agent_worker_loop, args=(
                    self.jobq, make_analyzer, limiter, self.budget,
                    self.store, self.records, stop,
                    self._on_start, self._on_step, self._on_found,
                    self._on_done), daemon=True)
                t.start()
                return t

            self.autoscaler = monitor.Autoscaler(
                self.jobq, spawn, min_w=min_workers, max_w=max_workers,
                target_lag=target_lag)
            self.autoscaler.start()
            self.t0 = time.monotonic()

            threading.Thread(target=self._produce, args=(
                source, camera, assume_red, fps, max_jobs), daemon=True).start()
        return self.status()

    def _produce(self, source, camera, assume_red, fps, max_jobs):
        # producer stays cheap: track + the geometry/sequence monitors; vehicles
        # go out as CANDIDATES for the agentic worker (appearance checks run there)
        pipe = StreamPipeline(camera=camera, jobq=self.jobq, conf=self.conf,
                              assume_red=assume_red, enqueue_candidates=True,
                              max_jobs=max_jobs, fps=fps)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            for _, frame in FrameSource(source, sample_fps=fps).frames():
                if self._stop.is_set() or pipe.capped():
                    break
                pipe.process(frame, ts)
        finally:
            self.jobq.join()
            self.autoscaler.stop()
            self.running = False

    def stop(self):
        self._stop.set()
        return {"stopping": True}

    def status(self):
        if self.jobq is None:
            return {"running": False}
        snap = monitor.snapshot(
            self.jobq, self.store, self.budget,
            self.autoscaler.active() if self.autoscaler else 0,
            self.t0 or time.monotonic())
        return {"running": self.running, "source": str(self.source),
                "target": self.max_jobs,
                "autoscale_events": self.autoscaler.events if self.autoscaler else [],
                **snap}
