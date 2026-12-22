"""Offline smoke test for the candidate streaming path (no models / no API)."""
import shutil
import tempfile

import numpy as np

from tva.common.schemas import Violation
from tva.pipeline.evidence import crop_candidate
from tva.stream.job_agent import JobAnalyzer, _save_all, _top_route
from tva.stream.jobqueue import DurableJobQueue, Job

img = np.zeros((200, 300, 3), dtype=np.uint8)


class B:  # minimal box with just the attrs crop_candidate reads
    x1, y1, x2, y2 = 100, 120, 160, 180
    width, height = 60, 60


# 1) crop_candidate pads upward (for the rider) and stays in-bounds
c = crop_candidate(img, B())
assert c.shape == (132, 90, 3), c.shape          # y:60->192, x:85->175
print("crop_candidate OK", c.shape)

# 2) durable queue round-trips a CANDIDATE job (violation=None)
d = tempfile.mkdtemp()
q = DurableJobQueue(qdir=d, on_full="block")
job = Job(crop=img, violation=None, camera_id="cam",
          timestamp="2026-06-20 00:00:00", seq=1, track_id=7)
assert job.key() == "cam:7:CANDIDATE", job.key()
assert q.put(job) is True
q2 = DurableJobQueue(qdir=d, on_full="block")     # reload from disk (recovery)
assert q2.stats["recovered"] == 1, q2.stats
j2 = q2.get(timeout=1)
assert j2.violation is None and j2.track_id == 7 and j2.crop.shape == img.shape
print("queue candidate round-trip OK")

# 3) _save_all -> one record per violation; _top_route prefers AUTO_ISSUE
class FakeStore:
    def save(self, crop, v, cam, ts, rec_id, plate="", pconf=0.0, reasoning=""):
        return "AUTO_ISSUE" if v.confidence >= 0.7 and plate else "REVIEW"

vs = [Violation(type="HELMET", confidence=0.9, x1=0, y1=0, x2=10, y2=10, note="no helmet"),
      Violation(type="TRIPLE_RIDING", confidence=1.0, x1=0, y1=0, x2=10, y2=10, note="3 heads")]
recs = []
job2 = Job(crop=img, violation=None, camera_id="cam",
           timestamp="2026-06-20 00:00:00", seq=5, track_id=1)
routes = _save_all(FakeStore(), job2, vs, "KA01AB1234", 0.8, "{}", recs)
assert len(recs) == 2 and recs[0]["id"].endswith("_5") and recs[1]["id"].endswith("_5_2"), recs
assert _top_route(routes) == "AUTO_ISSUE" and _top_route([]) == "", routes
print("_save_all / _top_route OK")

# 4) JobAnalyzer gating: no plate budget -> agent skipped, no VLM constructed
ja = JobAnalyzer(detector=None, pose=None, helmet=None, sam=None, plate=None, rules=None)
assert ja.can_run is False and ja.helmet_vlm is None
print("JobAnalyzer.can_run gating OK")

shutil.rmtree(d, ignore_errors=True)
print("ALL_SMOKE_OK")
