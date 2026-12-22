"""Slow-path worker. Writes evidence to the EvidenceStore, acks only on success
(at-least-once); errors -> fail() (retry then dead-letter).

Supports a stop_event so the autoscaler can retire it, and a work_delay to
simulate processing time in autoscale demos. Plate VLM is rate-limited + capped.
"""

import queue
import time


def worker_loop(jobq, make_reader, limiter, budget, store, records,
                stop_event=None, work_delay=0.0):
    reader = make_reader()
    while True:
        if stop_event is not None and stop_event.is_set():
            return
        try:
            job = jobq.get(timeout=0.5 if stop_event is not None else None)
        except queue.Empty:
            continue                        # let the stop_event check run
        if job is None:                     # shutdown sentinel
            jobq.task_done()
            return
        try:
            if job.violation is None:       # CANDIDATE: needs the agentic worker
                jobq.ack(job)               # this simple worker can't analyse it
                continue
            if work_delay:
                time.sleep(work_delay)
            plate, pconf = "", 0.0
            if reader is not None and budget.take():
                limiter.acquire()
                try:
                    plates = reader.read(job.crop)
                except Exception:
                    plates = []             # API hiccup -> abstain (still recorded)
                if plates:
                    plate, pconf = plates[0].text, plates[0].conf

            rec_id = (f"{job.camera_id}_"
                      f"{job.timestamp.replace(':', '').replace(' ', '_')}_{job.seq}")
            route = store.save(job.crop, job.violation, job.camera_id,
                               job.timestamp, rec_id, plate, pconf)
            records.append({"id": rec_id, "plate": plate, "route": route})
            jobq.ack(job)                   # commit only on success
        except Exception:
            jobq.fail(job)                  # retry, then dead-letter
        finally:
            jobq.task_done()
