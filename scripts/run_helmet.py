"""
Step 3 - Helmet violation detection.

Run:
    .venv\\Scripts\\python.exe scripts\\step3_helmet.py data\\samples\\riders1.jpg
"""

import argparse
from pathlib import Path

import cv2

from tva.violations.helmet import HelmetChecker, draw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="models/weights/helmet.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"couldn't read image: {args.image}")

    checker = HelmetChecker(weights=args.weights, conf=args.conf)
    dets, violations = checker.check(image)

    print(f"heads detected: {len(dets)}")
    for d in dets:
        print(f"  {d}")
    print(f"violations: {len(violations)}")
    for v in violations:
        print(f"  {v}")

    out = draw(image, dets, violations)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_helmet.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


