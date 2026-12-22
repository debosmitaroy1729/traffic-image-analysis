"""SAM 3 concept segmentation via the fal.ai hosted API.

We run SAM 3 remotely instead of locally - the 848M model OOMs on a 4GB GPU,
and the hosted endpoint takes a text prompt (e.g. "head") and returns a mask
per matching instance, so the instance count is just len(results).

Note: this uploads the (cropped) image to fal.ai and costs a small amount per
call. Fine for a demo; for real enforcement, images leaving the premises is a
data-governance concern -> would self-host then.
"""

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()  # pull FAL_KEY from .env into the environment

ENDPOINT = "fal-ai/sam-3/image"
CACHE_DIR = Path(".cache/sam3")  # cache results so re-runs don't re-charge the API


class SAM3Counter:
    def __init__(self, conf=0.4, max_masks=12, min_area=0.002, max_area=0.06):
        self.conf = conf
        self.max_masks = max_masks
        self.min_area = min_area   # head must be at least this frac of the image
        self.max_area = max_area   # ...and at most this (drops torso/person masks)
        if not os.environ.get("FAL_KEY"):
            raise RuntimeError("FAL_KEY not set (add it to .env)")

    def detect(self, image, concept):
        """Return list of (box, score) for every instance of `concept`."""
        import fal_client

        # the API needs a URL, so upload the crop to fal storage
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            path = tmp.name
        cv2.imwrite(path, image)
        try:
            url = fal_client.upload_file(path)
            result = fal_client.subscribe(ENDPOINT, arguments={
                "image_url": url,
                "prompt": concept,
                "return_multiple_masks": True,
                "max_masks": self.max_masks,
                "apply_mask": False,
            })
        finally:
            os.remove(path)

        data = result.get("data", result) if isinstance(result, dict) else result
        masks = data.get("masks") or []
        scores = data.get("scores")
        # this endpoint returns one mask per instance; scores/boxes are null,
        # so the instance count is just the number of masks
        if scores:
            masks = [m for m, s in zip(masks, scores) if s is None or s >= self.conf]
        return masks

    def count(self, image, concept):
        return len(self.detect(image, concept))

    def centroids(self, image, concept):
        """Return (x, y) pixel centroids of each instance, in image coords.

        The endpoint gives masks but null boxes, so we derive each instance's
        location from its mask (centroid of the foreground pixels). Results are
        cached by image hash so repeated dev runs don't re-charge the API.
        """
        key = self._cache_key(image, concept)
        cached = self._cache_get(key)
        if cached is not None:
            return [tuple(p) for p in cached]

        H, W = image.shape[:2]
        pts = []
        for m in self.detect(image, concept):
            url = m["url"] if isinstance(m, dict) else m
            data = urllib.request.urlopen(url).read()
            mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            mh, mw = mask.shape[:2]
            ys, xs = np.nonzero(mask > 127)
            if not len(xs):
                continue
            # a head is small; drop person/torso-sized masks and specks
            area_frac = len(xs) / (mw * mh)
            if not (self.min_area <= area_frac <= self.max_area):
                continue
            # the API may resize the image, so scale centroid back to input
            cx = xs.mean() * W / mw
            cy = ys.mean() * H / mh
            pts.append((int(cx), int(cy)))

        self._cache_put(key, pts)
        return pts

    def _cache_key(self, image, concept):
        h = hashlib.md5(image.tobytes()).hexdigest()
        return f"{h}_{concept}_{self.min_area}_{self.max_area}_{self.max_masks}"

    def _cache_get(self, key):
        f = CACHE_DIR / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        return None

    def _cache_put(self, key, pts):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(pts))
