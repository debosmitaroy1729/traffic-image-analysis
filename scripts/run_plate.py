"""
Step 6 - License plate detection + OCR.

Run:
    .venv\\Scripts\\python.exe scripts\\step6_plate.py data\\samples\\triple.jpg
"""

import argparse
from pathlib import Path

import cv2

from tva.perception.plate import PlateReader, draw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"couldn't read image: {args.image}")

    reader = PlateReader(conf=args.conf)
    plates = reader.read(image)

    print(f"plates found: {len(plates)}")
    for pr in plates:
        print(f"  {pr}")

    out = draw(image, plates)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{Path(args.image).stem}_plate.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


