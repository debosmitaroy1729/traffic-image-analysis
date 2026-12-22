"""Frame ingestion: yield sampled frames from a video, RTSP stream, webcam,
or a folder of images (handy for testing without a real video)."""

import os

import cv2

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


class FrameSource:
    def __init__(self, source, sample_fps=2):
        # source: video path, RTSP url, webcam index (int), or image folder
        self.source = source
        self.sample_fps = sample_fps

    def frames(self):
        if isinstance(self.source, str) and os.path.isdir(self.source):
            yield from self._from_folder()
        else:
            yield from self._from_capture()

    def _from_folder(self):
        files = sorted(f for f in os.listdir(self.source)
                       if f.lower().endswith(IMG_EXT))
        for i, name in enumerate(files):
            img = cv2.imread(os.path.join(self.source, name))
            if img is not None:
                yield i, img

    def _from_capture(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise SystemExit(f"could not open source: {self.source}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(src_fps / self.sample_fps))  # keep ~sample_fps
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                yield idx, frame
            idx += 1
        cap.release()
