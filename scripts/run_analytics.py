"""
Analytics over the evidence DB (SQLite now, Postgres-swappable).

Run:
    .venv\\Scripts\\python.exe scripts\\run_analytics.py
    .venv\\Scripts\\python.exe scripts\\run_analytics.py --route REVIEW
    .venv\\Scripts\\python.exe scripts\\run_analytics.py --plate J6Y
"""

import argparse
import json

from tva.pipeline.store import EvidenceStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--violation", default=None)
    parser.add_argument("--route", default=None)
    parser.add_argument("--plate", default=None)
    parser.add_argument("--camera", default=None)
    args = parser.parse_args()

    store = EvidenceStore()
    print("=== summary ===")
    print(json.dumps(store.summary(), indent=2))

    if args.violation or args.route or args.plate or args.camera:
        hits = store.query(violation=args.violation, route=args.route,
                           plate=args.plate, camera=args.camera)
        print(f"\n=== search hits: {len(hits)} ===")
        for r in hits:
            print(f"  {r['id']}: {r['vehicle']} plate={r['plate'] or 'NONE'} "
                  f"{r['violation_type']} -> {r['route']}")


if __name__ == "__main__":
    main()
