"""Stage 1: classify the scene to pick a preprocessing branch.

Two backends: a cheap pixel heuristic (default, free) and a VLM classifier
(reuses VLMClient with a scene role). SceneClassifier tries the VLM first and
falls back to the heuristic - matching the VEGA design (VLM primary, heuristic
fallback).
"""

import cv2

SCENES = ["CLEAN", "NIGHT", "HAZY", "BLUR", "GLARE", "RAIN"]


def classify_scene(image):
    """Fast pixel heuristic -> one of SCENES."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < 60:
        return "NIGHT"
    if blur < 80:
        return "BLUR"
    if contrast < 45 and brightness > 110:
        return "HAZY"
    if brightness > 200:
        return "GLARE"
    return "CLEAN"


ROLE = (
    "You classify a traffic camera image by its capture condition. "
    "Reply ONLY JSON: {\"scene\": one of "
    "[CLEAN, NIGHT, HAZY, BLUR, GLARE, RAIN]}."
)


class SceneClassifier:
    def __init__(self, use_vlm=False, vlm=None):
        self.use_vlm = use_vlm
        self._vlm = vlm

    def _vlm_client(self):
        if self._vlm is None:
            from tva.models.vlm import VLMClient
            self._vlm = VLMClient(role=ROLE)
        return self._vlm

    def classify(self, image):
        if self.use_vlm:
            try:
                scene = self._vlm_client().ask_json(
                    "Classify this image.", image=image).get("scene", "")
                if scene in SCENES:
                    return scene
            except Exception:
                pass  # fall back to heuristic
        return classify_scene(image)
