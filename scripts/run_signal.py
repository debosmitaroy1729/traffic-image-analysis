"""
Real-time - traffic-signal violations (red-light / stop-line) over tracks.

Needs: tracking (Step 2) + a calibrated camera (config/cameras/<id>.yaml).
A vehicle crossing the stop line while the signal is RED -> RED_LIGHT.

Run:
    .venv\\Scripts\\python.exe scripts\\run_signal.py data\\samples\\traffic.mp4 --camera traffic --fps 10
    .venv\\Scripts\\python.exe scripts\\run_signal.py data\\samples\\traffic.mp4 --camera traffic --fps 10 --assume-red
"""

import argparse

from tva.context import store
from tva.perception.tracker import Tracker
from tva.scene.signal import read_signal
from tva.stream.source import FrameSource
from tva.violations.signal import SignalMonitor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--camera", default="traffic")
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--assume-red", action="store_true",
                   help="force signal=RED (demo the decision when the lamp is unreadable)")
    args = p.parse_args()

    ctx = store.load(args.camera)
    if not ctx.calibrated:
        raise SystemExit(f"camera '{args.camera}' not calibrated (no stop line) -> would DEFER")

    tracker = Tracker(conf=args.conf)
    monitor = SignalMonitor(ctx)
    src = FrameSource(int(args.source) if args.source.isdigit() else args.source,
                      sample_fps=args.fps)

    states, viols = {}, 0
    for idx, frame in src.frames():
        dets = tracker.update(frame)
        state = "RED" if args.assume_red else read_signal(frame, ctx.signal_roi)
        states[state] = states.get(state, 0) + 1
        for v, _tid in monitor.update(dets, state):
            print(f"frame {idx:5d}: {v.type} - {v.note}")
            viols += 1

    print(f"\nsignal states read: {states}")
    print(f"stop-line crossings detected: {monitor.crossings}")
    print(f"red-light violations: {viols}")


if __name__ == "__main__":
    main()
