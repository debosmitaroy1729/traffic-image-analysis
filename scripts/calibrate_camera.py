"""
Interactive camera calibration -> config/cameras/<id>.yaml.

Click 2 points for the STOP LINE, then 2 corners for the SIGNAL ROI, then press
's' to save. Needs a desktop (GUI window) - won't run headless.

Run:
    .venv\\Scripts\\python.exe scripts\\calibrate_camera.py data\\samples\\traffic.mp4 --camera traffic
"""

import argparse
from pathlib import Path

import cv2
import yaml

pts = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append([x, y])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--camera", default="cam_001")
    args = p.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read a frame")

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_click)
    print("click: 2 pts = STOP LINE, then 2 pts = SIGNAL ROI corners; 's' to save, 'q' to quit")
    while True:
        vis = frame.copy()
        for i, (x, y) in enumerate(pts):
            cv2.circle(vis, (x, y), 5, (0, 255, 255), -1)
        if len(pts) >= 2:
            cv2.line(vis, tuple(pts[0]), tuple(pts[1]), (0, 0, 255), 2)
        if len(pts) == 4:
            cv2.rectangle(vis, tuple(pts[2]), tuple(pts[3]), (0, 255, 0), 2)
        cv2.imshow("calibrate", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s") and len(pts) == 4:
            cfg = {
                "stop_line": [pts[0], pts[1]],
                "travel_dir": [0, 1],
                "signal_roi": [pts[2][0], pts[2][1], pts[3][0], pts[3][1]],
            }
            out = Path("config/cameras") / f"{args.camera}.yaml"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"saved -> {out}")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
