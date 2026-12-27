import cv2
import numpy as np


def identify(vector, roster, threshold=0.55, margin=0.07):
    if not roster:
        return None
    scores = sorted(
        ((float(vector @ ref), key) for key, ref in roster.items()), reverse=True
    )
    if scores[0][0] < threshold or (
        len(scores) > 1 and scores[0][0] - scores[1][0] < margin
    ):
        return None
    return scores[0][1]


def eye_offset(frame, points):
    left, right = points[:2]
    width = max(1, int(np.linalg.norm(left - right) * 0.25))
    if width < 7:
        return None
    values = []
    for x, y in np.int32([left, right]):
        if (
            x < width
            or y < width
            or x + width >= frame.shape[1]
            or y + width >= frame.shape[0]
        ):
            return None
        patch = frame[y - width // 2 : y + width // 2, x - width : x + width]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if gray.std() < 8:
            return None
        _, cols = np.where(gray <= np.percentile(gray, 14))
        values.append(float(cols.mean() - width + 0.5) / width)
    return float(np.mean(values))


class Gate:
    def __init__(self):
        self.start = {}
        self.last = {}
        self.previous = None

    def step(self, signals, now):
        if self.previous is not None and now - self.previous > 3:
            self.start.clear()
        self.previous = now
        self.start = {s: self.start.get(s, now) for s in signals}
        ready = []
        for s, begin in self.start.items():
            if now - begin >= 1.4 and now - self.last.get(s, -100) >= 12:
                ready.append(s)
                self.last[s] = now
        return ready


def contains(box, point):
    x, y = point
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
