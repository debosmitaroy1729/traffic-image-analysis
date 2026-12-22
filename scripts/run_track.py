"""
Real-time Step 2 - tracking + per-track dedup.

Each vehicle keeps a stable track id across frames; the expensive "escalation"
(where SAM3/VLM/agent would run) happens ONCE per track, not per frame.

Run:
    .venv\\Scripts\\python.exe scripts\\run_track.py path\\to\\traffic.mp4 --fps 5
"""

import argparse

from tva.perception.tracker import Tracker, TrackRegistry
from tva.stream.source import FrameSource


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", help="video path / RTSP url / webcam index")
    p.add_argument("--fps", type=float, default=5)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--confirm", type=int, default=3, help="frames to confirm a track")
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    tracker = Tracker(conf=args.conf)
    registry = TrackRegistry(confirm_after=args.confirm)
    src = FrameSource(source, sample_fps=args.fps)

    frames = escalated = 0
    for idx, frame in src.frames():
        frames += 1
        dets = tracker.update(frame)
        registry.update([d.track_id for d in dets])
        for tid in registry.to_process():
            det = next((d for d in dets if d.track_id == tid), None)
            cls = det.cls_name if det else "?"
            print(f"frame {idx:5d}: ESCALATE track #{tid} ({cls}) -> run checks ONCE")
            registry.mark_processed(tid)   # never re-process this vehicle
            escalated += 1

    print(f"\nframes processed: {frames}")
    print(f"unique tracks seen: {len(registry.tracks)}")
    print(f"escalations (expensive checks run): {escalated}  "
          f"<- this is what you pay for, not per-frame")


if __name__ == "__main__":
    main()
