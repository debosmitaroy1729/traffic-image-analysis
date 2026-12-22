"""Box overlap helpers used to decide which detections belong together."""


def intersection(a, b):
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def iou(a, b):
    inter = intersection(a, b)
    if inter == 0:
        return 0.0
    return inter / (a.area + b.area - inter)


def io_min(a, b):
    """Intersection over the smaller box's area.

    Better than IoU for rider-on-vehicle: a small person box sitting inside a
    big vehicle box gives a high score even though their IoU is low.
    """
    inter = intersection(a, b)
    if inter == 0:
        return 0.0
    return inter / min(a.area, b.area)


def point_in_poly(pt, poly):
    """Ray-casting point-in-polygon test. `poly` is a list of (x, y) vertices.

    Used to decide whether a vehicle's ground-contact point falls inside a
    camera's no-parking zone."""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside
