"""Aggregate evidence records into stats / searchable summaries."""

import json
from collections import Counter
from pathlib import Path


def load_records(dirpath="outputs/evidence"):
    return [json.loads(f.read_text()) for f in Path(dirpath).glob("*.json")]


def summarize(records):
    by_type, by_route, by_cam, by_veh = Counter(), Counter(), Counter(), Counter()
    for r in records:
        by_route[r["route"]] += 1
        by_cam[r["camera_id"]] += 1
        by_veh[r["vehicle"]] += 1
        for v in r["violations"]:
            by_type[v["type"]] += 1
    return {
        "total": len(records),
        "by_violation": dict(by_type),
        "by_route": dict(by_route),
        "by_camera": dict(by_cam),
        "by_vehicle": dict(by_veh),
    }


def search(records, violation=None, route=None, camera=None, plate=None):
    out = []
    for r in records:
        if violation and not any(v["type"] == violation for v in r["violations"]):
            continue
        if route and r["route"] != route:
            continue
        if camera and r["camera_id"] != camera:
            continue
        if plate and plate.upper() not in r["plate"].upper():
            continue
        out.append(r)
    return out


def report(dirpath="outputs/evidence"):
    return summarize(load_records(dirpath))
