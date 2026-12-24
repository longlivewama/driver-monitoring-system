"""Make results/demo.mp4: short pieces of the test clips with the alerts drawn on them.

Usage: python tools/demo.py
It uses the same detector and rules as the app. The pieces were chosen because something
happens in them, so this is a showcase and not a measurement (see tools/score_alerts.py).
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dms import config  # noqa: E402
from dms.vision.detector import Detector  # noqa: E402
from dms.vision.rules import RULES, Monitor  # noqa: E402

PIECES = [("phone__omYyfbOQoZo", 0), ("smoking__o_OgnOZx2co", 28), ("drinking__B3KqwpO4KNs_b", 75),
          ("drowsy__q7-u5Ciqws0", 0), ("drinking__ER1Rfc78QU4_b", 84), ("eating-noseatbelt__0YmDCBQOiKc", 14),
          ("normal__YC50HeDETLc", 20)]
SIZE, SECONDS, FPS = (960, 540), 8, 30
BEFORE = 16  # seconds watched before each piece, for the rules that look back
SEEN, ALERT = (102, 209, 255), (94, 107, 255)


def fit(frame):
    scale = min(SIZE[0] / frame.shape[1], SIZE[1] / frame.shape[0])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    y, x = (SIZE[1] - small.shape[0]) // 2, (SIZE[0] - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def draw(frame, monitor, name):
    h, w = frame.shape[:2]
    for kind, (_, (x1, y1, x2, y2)) in monitor.shown.items():
        if kind != "no_seatbelt":
            colour = ALERT if kind in monitor.active else SEEN
            cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), colour, max(2, w // 400))
    canvas = fit(frame)
    if monitor.active:
        text = " + ".join(RULES[kind].title for kind in monitor.active)
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
        cv2.rectangle(canvas, (0, SIZE[1] - 54), SIZE, ALERT, -1)
        cv2.putText(canvas, text, ((SIZE[0] - width) // 2, SIZE[1] - 17), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    detector = Detector()
    out = os.path.join(ROOT, "results/demo.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, SIZE)
    for name, start in PIECES:
        cap = cv2.VideoCapture(os.path.join(ROOT, f"test_videos/driving/{name}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        first = max(0, start - BEFORE)
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(first * fps))
        monitor, frames, step, alerts = Monitor(), [], max(1, round(fps / config.FPS)), set()
        for index in range(round((start + SECONDS - first) * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            second = first + index / fps
            if index % step == 0:
                monitor.update(detector.look(frame, second))
            if second >= start:
                alerts.update(monitor.active)
                frames.append(draw(frame, monitor, name.split("__")[0] + " clip"))
        cap.release()
        for k in range(round(len(frames) * FPS / fps)):  # a fixed rate whatever the source rate is
            writer.write(frames[min(len(frames) - 1, int(k * fps / FPS))])
        print(f"{name} from {start} s: {', '.join(sorted(alerts)) or 'no alert'}")
    writer.release()
    if shutil.which("ffmpeg"):  # the same picture in a much smaller file
        small = out.replace(".mp4", "_small.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", small], check=True)
        os.replace(small, out)
    print("saved", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
