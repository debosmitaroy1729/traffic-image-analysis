"""Read the lit lamp from the signal ROI (the camera is fixed, so the light is
always in the same pixels). Color-based: whichever of red/amber/green has the
most saturated-bright pixels in the ROI."""

import cv2
import numpy as np


def read_signal(frame, roi):
    if roi is None:
        return "UNKNOWN"
    x1, y1, x2, y2 = roi
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return "UNKNOWN"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, (0, 80, 80), (10, 255, 255)) |
           cv2.inRange(hsv, (170, 80, 80), (180, 255, 255)))
    amber = cv2.inRange(hsv, (15, 80, 80), (35, 255, 255))
    green = cv2.inRange(hsv, (40, 50, 50), (90, 255, 255))

    counts = {"RED": int(np.count_nonzero(red)),
              "AMBER": int(np.count_nonzero(amber)),
              "GREEN": int(np.count_nonzero(green))}
    state = max(counts, key=counts.get)
    return state if counts[state] > 0 else "UNKNOWN"
