"""
Real-time streaming pipeline (Steps 4-6): durable queue + worker pool +
rate-limit/budget + evidence store + metrics endpoint + autoscaler.

Examples:
  # normal run
  ... run_pipeline.py data\\samples\\traffic.mp4 --camera traffic --assume-red --max 6
  # durability: enqueue only (persist), then recover + drain
  ... run_pipeline.py data\\samples\\traffic.mp4 --camera traffic --assume-red --max 6 --no-workers
  ... run_pipeline.py data\\samples\\traffic.mp4 --no-producer
  # autoscale demo: recover a backlog, scale workers on lag
  ... run_pipeline.py data\\samples\\traffic.mp4 --no-producer --autoscale --work-delay 0.3 --budget 0
  # metrics: serve Prometheus /metrics + /health
  ... run_pipeline.py data\\samples\\traffic.mp4 --assume-red --max 6 --metrics-port 9000
"""

import argparse
import json
import threading
import time
from datetime import datetime

from tva.common.ratelimit import Budget, TokenBucket
from tva.perception.plate import PlateReader
from tva.pipeline.store import EvidenceStore
from tva.stream import monitor
from tva.stream.jobqueue import DurableJobQueue
from tva.stream.pipeline import StreamPipeline
from tva.stream.source import FrameSource
from tva.stream.worker import worker_loop
from tva.violations.helmet import HelmetChecker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--camera", default="traffic")
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--assume-red", action="store_true")
    p.add_argument("--max", type=int, default=6)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--rate", type=float, default=3)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--qdir", default="outputs/queue")
    p.add_argument("--maxsize", type=int, default=200)
    p.add_argument("--on-full", choices=["block", "drop"], default="block")
    p.add_argument("--no-workers", action="store_true")
    p.add_argument("--no-producer", action="store_true")
    p.add_argument("--metrics-port", type=int, default=None)
    p.add_argument("--autoscale", action="store_true")
    p.add_argument("--min-workers", type=int, default=1)
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--target-lag", type=int, default=10)
    p.add_argument("--work-delay", type=float, default=0.0, help="simulate work (autoscale demo)")
    args = p.parse_args()

    jobq = DurableJobQueue(qdir=args.qdir, maxsize=args.maxsize, on_full=args.on_full)
    if jobq.stats["recovered"]:
        print(f"RECOVERED {jobq.stats['recovered']} unacked jobs from disk")

    limiter = TokenBucket(rate=args.rate)
    budget = Budget(max_calls=args.budget)
    store = EvidenceStore()
    records = []
    t0 = time.monotonic()

    def make_reader():
        return PlateReader(conf=args.conf)

    autoscaler, workers = None, []
    if args.no_workers:
        n_workers = lambda: 0
    elif args.autoscale:
        def spawn(stop):
            t = threading.Thread(target=worker_loop, args=(
                jobq, make_reader, limiter, budget, store, records, stop,
                args.work_delay), daemon=True)
            t.start()
            return t
        autoscaler = monitor.Autoscaler(jobq, spawn, min_w=args.min_workers,
                                        max_w=args.max_workers, target_lag=args.target_lag)
        autoscaler.start()
        n_workers = autoscaler.active
    else:
        for _ in range(args.workers):
            t = threading.Thread(target=worker_loop, args=(
                jobq, make_reader, limiter, budget, store, records, None,
                args.work_delay), daemon=True)
            t.start()
            workers.append(t)
        n_workers = lambda: len(workers)

    if args.metrics_port:
        monitor.serve_metrics(
            lambda: monitor.snapshot(jobq, store, budget, n_workers(), t0),
            port=args.metrics_port)
        print(f"metrics: http://127.0.0.1:{args.metrics_port}/metrics  (and /health)")

    if not args.no_producer:
        pipe = StreamPipeline(camera=args.camera, jobq=jobq, conf=args.conf,
                              assume_red=args.assume_red,
                              helmet_checker=HelmetChecker(), max_jobs=args.max)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for idx, frame in FrameSource(
                int(args.source) if args.source.isdigit() else args.source,
                sample_fps=args.fps).frames():
            pipe.process(frame, ts)
            if pipe.capped():
                break
        print(f"PRODUCER done: enqueued {pipe.enqueued} in {time.monotonic()-t0:.1f}s "
              f"(lag={jobq.qsize()})")

    if not args.no_workers:
        jobq.join()
        if autoscaler:
            autoscaler.stop()
            print(f"autoscale events (action, lag, workers): {autoscaler.events}")
        else:
            for _ in workers:
                jobq.put_sentinel()
        print(f"WORKERS done in {time.monotonic()-t0:.1f}s")

    print("queue stats:", json.dumps(jobq.snapshot()))
    print("DB summary:", json.dumps(store.summary()))


if __name__ == "__main__":
    main()
