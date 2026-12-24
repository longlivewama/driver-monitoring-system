"""Everything the models can see in one frame. No thresholds for alerts here: see rules.py.

Each behaviour comes from the source that measured best (docs/RESULTS.md):
  phone          models/coco_yolo11s.pt (ready-made COCO model), whole frame and again zoomed on the driver
  drink          models/coco_yolo11s.pt, whole frame
  seatbelt       models/last.pt, whole frame
  closed eyes    models/last.pt on a crop of the driver's head
  smoking        models/behaviour_v3.pt, frame stretched to 640x640
  head direction models/face_landmarker.task (Google MediaPipe) on the head crop; also says how closed the eyes are
"""
import math
import os
from dataclasses import dataclass, field

import cv2
import torch
from ultralytics import YOLO

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
LOWEST = 0.15  # weakest box kept; the alert thresholds are higher
# a closed-eye box this wide is a whole face, not an eye: share of the frame, or of the face when one is found
EYE_MAX, EYE_OF_FACE = 0.08, 0.45
COCO = {"person": "person", "cell phone": "phone", "cup": "drink", "bottle": "drink"}


@dataclass
class Look:
    """One frame. Every box is (x1, y1, x2, y2) in shares of the frame, 0 to 1."""
    second: float = 0.0
    driver: tuple | None = None
    head: tuple | None = None  # the square the eyes and the face are searched in
    hits: dict = field(default_factory=dict)  # label -> [(confidence, box), ...]
    face: dict | None = None  # box, yaw, pitch (degrees), blink (0 open to 1 closed), down

    def best(self, label):
        return max((conf for conf, _ in self.hits.get(label, [])), default=0.0)


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def head_square(driver, w, h):
    """Square at the top of the driver's box, in pixels."""
    x1, y1, x2, _ = driver
    side = max((x2 - x1) * 0.65, 0.15 * w)
    top = int(max(0, y1 - 0.05 * side))
    left = int(max(0, (x1 + x2) / 2 - side / 2))
    return left, top, int(min(w, left + side)), int(min(h, top + side))


def driver_area(driver, w, h):
    """The driver's box with some room around it, in pixels."""
    x1, y1, x2, y2 = driver
    dx, dy = 0.15 * (x2 - x1), 0.1 * (y2 - y1)
    return int(max(0, x1 - dx)), int(max(0, y1 - dy)), int(min(w, x2 + dx)), int(min(h, y2 + dy))


def to_frame(area, w, h):
    """Return a function that turns shares of this area into shares of the frame."""
    left, top, right, bottom = area
    return lambda box: ((left + box[0] * (right - left)) / w, (top + box[1] * (bottom - top)) / h,
                        (left + box[2] * (right - left)) / w, (top + box[3] * (bottom - top)) / h)


class Detector:
    def __init__(self, face=True):
        self.device = pick_device()
        self.coco = YOLO(os.path.join(MODELS, "coco_yolo11s.pt"))
        self.base = YOLO(os.path.join(MODELS, "last.pt"))
        self.behaviour = YOLO(os.path.join(MODELS, "behaviour_v3.pt"))
        self.landmarker = self._face_model() if face else None

    @staticmethod
    def _face_model():
        from mediapipe.tasks import python as tasks
        from mediapipe.tasks.python import vision
        return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=os.path.join(MODELS, "face_landmarker.task")),
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def _boxes(self, model, image):
        res = model.predict(image, conf=LOWEST, imgsz=640, verbose=False, device=self.device)[0]
        for cls, conf, box in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxyn.tolist()):
            yield model.names[int(cls)], round(conf, 3), box

    def look(self, frame, second=0.0):
        h, w = frame.shape[:2]
        seen = Look(second=second)

        def add(label, conf, box):
            seen.hits.setdefault(label, []).append((conf, tuple(round(v, 4) for v in box)))

        people = []
        for name, conf, box in self._boxes(self.coco, frame):
            label = COCO.get(name)
            if label == "person" and conf >= 0.25:
                people.append(box)
            elif label and label != "person":
                add(label, conf, box)
        if people:  # the largest person is the driver
            seen.driver = tuple(round(v, 4) for v in max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))

        for name, conf, box in self._boxes(self.base, frame):
            if name == "Seatbelt":
                add("seatbelt", conf, box)

        for name, conf, box in self._boxes(self.behaviour, cv2.resize(frame, (640, 640))):
            if name == "smoking":
                add("smoking", conf, box)

        area = (0, 0, w, h)
        if seen.driver:
            x1, y1, x2, y2 = seen.driver
            driver = (x1 * w, y1 * h, x2 * w, y2 * h)
            area = head_square(driver, w, h)
            zoom = driver_area(driver, w, h)  # a phone is small: look again from closer
            whole = to_frame(zoom, w, h)
            for name, conf, box in self._boxes(self.coco, frame[zoom[1]:zoom[3], zoom[0]:zoom[2]]):
                if COCO.get(name) == "phone":
                    add("phone", conf, whole(box))
        left, top, right, bottom = area
        head = frame[top:bottom, left:right]
        if head.size == 0:
            return seen
        seen.head = tuple(round(v, 4) for v in (left / w, top / h, right / w, bottom / h))
        whole = to_frame(area, w, h)
        if self.landmarker:
            seen.face = self._face(head, whole)
        widest = EYE_MAX
        if seen.face:  # a laptop camera is close, so the eyes look big: measure them against the face
            widest = max(EYE_MAX, EYE_OF_FACE * (seen.face["box"][2] - seen.face["box"][0]))
        for name, conf, box in self._boxes(self.base, cv2.resize(head, (640, 640))):
            box = whole(box)
            if name == "Drowsy" and box[2] - box[0] <= widest:
                add("eyes closed", conf, box)
        return seen

    def _face(self, head, whole):
        import mediapipe as mp
        scale = 480 / max(head.shape[:2])
        if scale > 1:
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                              data=cv2.cvtColor(head, cv2.COLOR_BGR2RGB)))
        if not res.face_landmarks:
            return None
        xs, ys = [p.x for p in res.face_landmarks[0]], [p.y for p in res.face_landmarks[0]]
        shape = {c.category_name: c.score for c in res.face_blendshapes[0]}
        m = res.facial_transformation_matrixes[0]
        return {"box": tuple(round(v, 4) for v in whole((min(xs), min(ys), max(xs), max(ys)))),
                "yaw": round(math.degrees(math.atan2(m[0, 2], m[2, 2])), 1),
                "pitch": round(math.degrees(math.asin(max(-1, min(1, -m[1, 2])))), 1),
                "blink": round((shape["eyeBlinkLeft"] + shape["eyeBlinkRight"]) / 2, 3),
                "down": round((shape["eyeLookDownLeft"] + shape["eyeLookDownRight"]) / 2, 3)}
