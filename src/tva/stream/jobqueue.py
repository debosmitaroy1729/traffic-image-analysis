"""A durable job queue that emulates the guarantees Kafka would give us, locally.

Implemented here (single-node):
  - durability + crash recovery : jobs persist to disk; unacked jobs reload on start
  - at-least-once + ack/commit  : a job is removed only after ack(); else it survives
  - retries + dead-letter       : repeated failures move to a dead/ folder
  - idempotency                 : processed keys persist; the same offender isn't redone
  - backpressure                : bounded, with on_full = block | drop (+ shed metric)
  - lag / metrics               : stats() exposes depth and counters
  - consumer-group load balance : a shared queue drained by a worker pool

NOT here (these genuinely need a distributed log): partitioned ordering across
machines, and independent multi-consumer fan-out of the same stream.
"""

import json
import queue
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

from tva.common.schemas import Violation


@dataclass
class Job:
    crop: object
    violation: object
    camera_id: str
    timestamp: str
    seq: int
    track_id: int = None
    retries: int = 0

    def key(self):
        # idempotency key: one decision per (camera, vehicle, violation type)
        t = self.violation.type if self.violation else "CANDIDATE"
        return f"{self.camera_id}:{self.track_id}:{t}"


class DurableJobQueue:
    def __init__(self, qdir="outputs/queue", maxsize=200, on_full="block",
                 max_retries=2):
        self.dir = Path(qdir)
        self.pending = self.dir / "pending"
        self.dead = self.dir / "dead"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.dead.mkdir(parents=True, exist_ok=True)
        self.processed_log = self.dir / "processed.log"

        self._q = queue.Queue(maxsize)
        self.on_full = on_full
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self.stats = dict(enqueued=0, processed=0, shed=0, dead=0,
                          retried=0, recovered=0)
        self._done = self._load_processed()      # idempotency set (persisted)
        self._recover()                           # durability: reload unacked

    # ---------- persistence ----------
    def _paths(self, seq):
        return self.pending / f"{seq}.jpg", self.pending / f"{seq}.json"

    def _persist(self, job):
        img, meta = self._paths(job.seq)
        cv2.imwrite(str(img), job.crop)
        # violation is None for two-wheeler CANDIDATE jobs (the worker's agent
        # decides the violation); concrete jobs (e.g. red-light) carry one.
        meta.write_text(json.dumps({
            "violation": asdict(job.violation) if job.violation else None,
            "camera_id": job.camera_id,
            "timestamp": job.timestamp, "seq": job.seq,
            "track_id": job.track_id, "retries": job.retries}))

    def _load(self, seq):
        img, meta = self._paths(seq)
        m = json.loads(meta.read_text())
        return Job(crop=cv2.imread(str(img)),
                   violation=Violation(**m["violation"]) if m.get("violation") else None,
                   camera_id=m["camera_id"], timestamp=m["timestamp"],
                   seq=m["seq"], track_id=m["track_id"], retries=m["retries"])

    def _discard(self, seq):
        for p in self._paths(seq):
            if p.exists():
                p.unlink()

    def _load_processed(self):
        if self.processed_log.exists():
            return set(self.processed_log.read_text().split())
        return set()

    def _mark_done(self, key):
        with self._lock:
            self._done.add(key)
            with self.processed_log.open("a") as f:
                f.write(key + "\n")

    def _recover(self):
        for meta in sorted(self.pending.glob("*.json"), key=lambda p: int(p.stem)):
            job = self._load(int(meta.stem))
            if job.key() in self._done:           # already handled -> drop
                self._discard(job.seq)
                continue
            self._q.put(job)
            self.stats["recovered"] += 1
            self.stats["enqueued"] += 1

    # ---------- producer side ----------
    def put(self, job):
        if job.key() in self._done:               # idempotency: skip re-issue
            return False
        self._persist(job)                        # durable BEFORE enqueue
        if self.on_full == "drop":
            try:
                self._q.put_nowait(job)
            except queue.Full:
                self._discard(job.seq)
                with self._lock:
                    self.stats["shed"] += 1
                return False
        else:
            self._q.put(job)                      # block = backpressure
        with self._lock:
            self.stats["enqueued"] += 1
        return True

    # ---------- consumer side ----------
    def get(self, timeout=None):
        return self._q.get(timeout=timeout)

    def ack(self, job):
        self._mark_done(job.key())                # commit
        self._discard(job.seq)
        with self._lock:
            self.stats["processed"] += 1

    def fail(self, job):
        job.retries += 1
        if job.retries <= self.max_retries:
            with self._lock:
                self.stats["retried"] += 1
            self._persist(job)
            self._q.put(job)                      # redeliver
        else:
            img, meta = self._paths(job.seq)
            for p in (img, meta):
                if p.exists():
                    p.rename(self.dead / p.name)
            with self._lock:
                self.stats["dead"] += 1

    def put_sentinel(self):
        self._q.put(None)        # shutdown signal (bypasses persistence)

    def task_done(self):
        self._q.task_done()

    def join(self):
        self._q.join()

    def qsize(self):
        return self._q.qsize()

    def snapshot(self):
        return {**self.stats, "lag": self.qsize()}
