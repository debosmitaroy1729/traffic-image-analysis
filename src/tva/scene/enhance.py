"""Stage 2: enhance an image for detection based on the scene class."""

import cv2
import numpy as np


def _clahe(image, clip=2.0):
    # contrast-limited adaptive histogram equalisation on the L channel
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _gamma(image, g):
    table = (((np.arange(256) / 255.0) ** (1.0 / g)) * 255).astype("uint8")
    return cv2.LUT(image, table)


def enhance_lowlight(image):
    return _clahe(_gamma(image, 1.6), clip=2.5)


def dehaze(image):
    return _clahe(image, clip=3.0)


def sharpen(image):
    blur = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.5, blur, -0.5, 0)


def reduce_glare(image):
    return _gamma(image, 0.8)  # pull highlights down


def preprocess(image, scene):
    fn = {
        "NIGHT": enhance_lowlight,
        "HAZY": dehaze,
        "BLUR": sharpen,
        "GLARE": reduce_glare,
    }.get(scene)
    return fn(image) if fn else image
