"""Person detection with pose keypoints (YOLO-pose)."""

from ultralytics import YOLO

from tva.common.schemas import Detection, Person


class PoseEstimator:
    def __init__(self, model="models/weights/yolo11s-pose.pt", conf=0.35, device=None):
        self.model = YOLO(model)
        self.conf = conf
        self.device = device

    def detect(self, image):
        res = self.model(image, conf=self.conf, device=self.device, verbose=False)[0]
        kpts = res.keypoints

        people = []
        for i, b in enumerate(res.boxes):
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            det = Detection(cls_id=int(b.cls[0]), cls_name="person",
                            confidence=float(b.conf[0]), x1=x1, y1=y1, x2=x2, y2=y2)
            kp = []
            if kpts is not None:
                kp = [(float(p[0]), float(p[1]), float(p[2])) for p in kpts.data[i]]
            people.append(Person(box=det, keypoints=kp))
        return people
