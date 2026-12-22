"""
Real-time Step 1 - frame ingestion + sampling + empty-frame drop.

Run:
    .venv\\Scripts\\python.exe scripts\\run_stream.py data\\samples       # image folder
    .venv\\Scripts\\python.exe scripts\\run_stream.py path\\to\\video.mp4 --fps 2
    .venv\\Scripts\\python.exe scripts\\run_stream.py 0                    # webcam
"""

import argparse

from tva.models.detector import YOLODetector
from tva.stream.source import FrameSource


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", help="video path / RTSP url / webcam index / image folder")
    p.add_argument("--fps", type=float, default=2, help="sample rate")
    p.add_argument("--conf", type=float, default=0.35)
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    detector = YOLODetector(conf=args.conf)
    src = FrameSource(source, sample_fps=args.fps)

    processed = dropped = 0
    for idx, frame in src.frames():
        dets = detector.detect(frame)
        if not dets:                       # cheap gate: skip frames with nothing
            dropped += 1
            continue
        processed += 1
        veh = sum(1 for d in dets if d.cls_name != "person")
        ppl = sum(1 for d in dets if d.cls_name == "person")
        print(f"frame {idx:5d}: {veh} vehicles, {ppl} people")

    print(f"\nsampled-and-kept {processed} frames, dropped {dropped} empty")


if __name__ == "__main__":
    main()
