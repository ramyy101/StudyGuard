"""Local inference and candidate events for a human reviewer."""

from pathlib import Path
import os
import time
import cv2
import numpy as np


from signals import identify, eye_offset, contains, Gate


class Vision:
    def __init__(self, root):
        root = Path(root).resolve()
        folder = root / "models" / "buffalo_l"
        for name in ["det_10g.onnx", "w600k_r50.onnx", "1k3d68.onnx"]:
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        weights = root / "yolov8n.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from insightface.app import FaceAnalysis
        from ultralytics import YOLO

        self.faces = FaceAnalysis(
            name="buffalo_l",
            root=str(root),
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
            providers=["CPUExecutionProvider"],
        )
        self.faces.prepare(ctx_id=-1, det_size=(640, 640))
        self.objects = YOLO(str(weights), task="detect")
        self.reset()

    def reset(self):
        self.gate = Gate()
        self.positions = {}

    def enroll(self, frame):
        if frame is None:
            raise ValueError("Invalid photo")
        faces = self.faces.get(frame)
        if len(faces) != 1:
            raise ValueError("Use a photo of exactly one face")
        return faces[0].normed_embedding.astype("<f4").tobytes()

    def scan(self, frame, roster):
        now = time.monotonic()
        result = self.objects.predict(
            frame, classes=[0, 67], conf=0.48, verbose=False, device="cpu"
        )[0]
        people, phones = [], []
        for b in result.boxes:
            box = b.xyxy[0].cpu().numpy()
            if int(b.cls.item()) == 0:
                people.append(box)
            else:
                phones.append((box[:2] + box[2:]) / 2)
        signals = set()
        present = {}
        positions = {}
        for face in self.faces.get(frame):
            sid = identify(face.normed_embedding, roster)
            if sid is None or sid in present:
                continue
            x, y, x2, y2 = face.bbox
            center = np.array([(x + x2) / 2, (y + y2) / 2])
            scale = max(1, x2 - x)
            bodies = [b for b in people if contains(b, center)]
            body = None
            if len(bodies) == 1:
                b = bodies[0]
                body = (b[:2] + b[2:]) / 2
                if any(
                    contains(b, p) and sum(contains(q, p) for q in people) == 1
                    for p in phones
                ):
                    signals.add((sid, "Possible phone nearby"))
            pitch, yaw, roll = face.pose
            gaze = eye_offset(frame, face.kps)
            if abs(yaw) > 27 or (gaze is not None and abs(gaze) > 0.35):
                signals.add((sid, "Looking away"))
            if abs(roll) > 24 or abs(pitch) > 32:
                signals.add((sid, "Head tilt"))
            if sid in self.positions:
                prev, old_body, old_time = self.positions[sid]
                if now - old_time < 2 and (
                    np.linalg.norm(center - prev) > 0.19 * scale
                    or (
                        body is not None
                        and old_body is not None
                        and np.linalg.norm(body - old_body) > 0.24 * scale
                    )
                ):
                    signals.add((sid, "Rapid head or body motion"))
            positions[sid] = (center, body, now)
            present[sid] = (center, scale, yaw)
        for sid, (center, size, yaw) in present.items():
            if any(
                other != sid
                and abs(yaw) > 20
                and abs(angle) > 20
                and angle * yaw < 0
                and np.linalg.norm(center - p) < 3.6 * max(size, width)
                for other, (p, width, angle) in present.items()
            ):
                signals.add((sid, "Possible interaction"))
            cv2.putText(
                frame,
                sid,
                tuple(np.int32(center)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (40, 220, 180),
                2,
            )
        self.positions = positions
        for b in phones:
            cv2.circle(frame, tuple(np.int32(b)), 15, (0, 160, 255), 2)
        return set(present), self.gate.step(signals, now)
