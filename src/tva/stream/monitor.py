"""Ops: metrics snapshot, a Prometheus/health HTTP endpoint, and an autoscaler.

No new dependencies - the metrics server is stdlib http.server. The autoscaler
grows/shrinks the worker pool based on queue lag, between [min, max].
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def snapshot(jobq, store, budget, n_workers, t0):
    q = jobq.snapshot()
    s = store.summary()
    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "uptime_s": round(elapsed, 1),
        "workers": n_workers,
        "queue_lag": q["lag"],
        "enqueued": q["enqueued"], "processed": q["processed"],
        "shed": q["shed"], "dead": q["dead"], "retried": q["retried"],
        "throughput_per_s": round(q["processed"] / elapsed, 2),
        "api_calls": budget.used,
        "violations_total": s["total"],
        "by_route": s["by_route"],
    }


def prometheus(snap):
    lines = []
    for k, v in snap.items():
        if isinstance(v, (int, float)):
            lines.append(f"tva_{k} {v}")
        elif isinstance(v, dict):
            for kk, vv in v.items():
                lines.append(f'tva_{k}{{label="{kk}"}} {vv}')
    return "\n".join(lines) + "\n"


def serve_metrics(get_snapshot, port=9000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            if self.path.startswith("/metrics"):
                self._send(200, prometheus(get_snapshot()), "text/plain")
            elif self.path.startswith("/health"):
                self._send(200, json.dumps({"status": "ok"}), "application/json")
            else:
                self._send(404, "not found", "text/plain")

    srv = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def recommend(lag, n_workers, target_lag=10, min_w=1, max_w=8):
    if lag > target_lag and n_workers < max_w:
        return "up"
    if lag == 0 and n_workers > min_w:
        return "down"
    return "hold"


class Autoscaler:
    """Watch queue lag; scale the worker pool between [min_w, max_w]."""

    def __init__(self, jobq, spawn, min_w=1, max_w=6, target_lag=10, interval=1.0):
        self.jobq = jobq
        self.spawn = spawn            # spawn(stop_event) -> started Thread
        self.min_w, self.max_w = min_w, max_w
        self.target_lag, self.interval = target_lag, interval
        self.workers = []             # [(thread, stop_event)]
        self.events = []              # scaling log
        self._run = True

    def active(self):
        return sum(1 for _, s in self.workers if not s.is_set())

    def _add(self):
        stop = threading.Event()
        self.workers.append((self.spawn(stop), stop))

    def start(self):
        for _ in range(self.min_w):
            self._add()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            time.sleep(self.interval)
            lag, n = self.jobq.qsize(), self.active()
            rec = recommend(lag, n, self.target_lag, self.min_w, self.max_w)
            if rec == "up":
                self._add()
                self.events.append(("up", lag, n + 1))
            elif rec == "down":
                for _, s in self.workers:
                    if not s.is_set():
                        s.set()
                        self.events.append(("down", lag, n - 1))
                        break

    def stop(self):
        self._run = False
        for _, s in self.workers:
            s.set()
