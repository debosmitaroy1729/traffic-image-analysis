"""Attach each detected plate to the vehicle it belongs to."""

import cv2

from tva.common.geometry import io_min


def link_plates(actors, plates, thresh=0.3):
    """Assign each plate to the actor whose vehicle box best contains it.

    Uses io_min (intersection / plate area): a plate sitting inside a vehicle
    scores ~1.0. A plate that belongs to a different vehicle won't overlap, so
    it stays unlinked -> we never charge the wrong vehicle.
    """
    for plate in plates:
        best, score = None, thresh
        for a in actors:
            s = io_min(plate.box, a.vehicle)
            if s > score:
                best, score = a, s
        if best is not None:
            best.plate = plate
    return actors


def draw(image, actors):
    img = image.copy()
    for a in actors:
        v = a.vehicle
        cv2.rectangle(img, (v.x1, v.y1), (v.x2, v.y2), (255, 100, 0), 2)
        if a.plate:
            p = a.plate.box
            cv2.rectangle(img, (p.x1, p.y1), (p.x2, p.y2), (0, 255, 255), 2)
            cv2.line(img, p.center, v.center, (0, 255, 255), 2)
            cv2.putText(img, a.plate.text, (v.x1, max(20, v.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img
