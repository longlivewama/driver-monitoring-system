"""Score every class of every model on hand-labelled frames of the local clips.

Usage: python tools/score.py
A frame is positive for a class when the object is clearly visible (phone, cigarette or
vape, drink held in the hand, food held or at the mouth). Unclear frames are skipped.
All other frames are negative. Labels were made by eye on 2026-12-23.
Recall = share of positive frames detected. False alarms = negative frames with a hit.
"""
import os

import cv2
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["phone", "smoking", "drinking", "eating", "seatbelt", "drowsy"]


def span(a, b, step=1.0):
    return [round(a + step * i, 1) for i in range(int(round((b - a) / step)) + 1)]


# clip: (first second, step, number of frames, {class: (positive seconds, skipped seconds)})
LABELS = {
    "phone__Oz1KQ5GtA-E": (0.5, 1, 10, {}),
    "phone__PIBJLqJXEfM": (0.5, 1, 13, {"phone": (span(0.5, 12.5), [])}),
    "phone__joPV7nODH54": (0.5, 1, 20, {"phone": (span(3.5, 6.5), span(0.5, 2.5) + span(7.5, 11.5))}),
    "phone__kBA8WgPkiDU": (0.5, 1, 7, {"phone": (span(0.5, 4.5), [])}),
    "phone__omYyfbOQoZo": (0.5, 1, 16, {"phone": (span(0.5, 7.5), [8.5])}),
    "smoking-phone__ID7mcIFKAwc": (0.5, 1, 10, {"phone": (span(0.5, 5.5), [6.5]),
                                                "smoking": ([1.5, 2.5, 3.5], [])}),
    "smoking__K1C1PUoplfA": (0.5, 4.2, 29, {"smoking": ([8.9, 63.5, 118.1],
                             [4.7, 29.9, 92.9, 97.1, 101.3, 105.5, 109.7, 113.9])}),
    "smoking__o_OgnOZx2co": (0.5, 4.2, 29, {"smoking": (
        [0.5, 8.9, 21.5, 25.7, 29.9, 38.3, 59.3, 63.5, 67.7, 76.1, 80.3, 84.5,
         88.7, 92.9, 101.3, 109.7, 113.9, 118.1], [4.7, 34.1, 42.5, 46.7, 50.9, 55.1, 97.1, 105.5])}),  # hand-only frames removed below
    "drinking__B3KqwpO4KNs_b": (1.0, 3, 40, {
        "drinking": ([31.0, 34.0, 37.0, 64.0, 67.0, 85.0, 115.0],
                     [43.0, 46.0, 52.0, 70.0, 73.0, 76.0, 79.0, 82.0, 112.0]),
        "phone": ([76.0, 79.0], [7.0, 10.0, 19.0, 25.0, 28.0]),
        "eating": ([], [55.0, 58.0, 82.0, 91.0]),
        "smoking": ([], [43.0, 46.0, 52.0])}),
    "drinking__ER1Rfc78QU4_b": (1.0, 3, 40, {"drinking": ([70.0, 112.0, 115.0, 118.0], [])}),
    "eating-noseatbelt__0YmDCBQOiKc": (0.5, 1.05, 20, {"eating": (
        [0.5, 1.6, 2.6, 3.7, 4.7, 5.8, 6.8, 12.1, 13.1], [7.8, 11.0, 14.2, 15.2, 16.3, 17.3])}),
    "eating__05kdab4HesE": (0.5, 1, 18, {"eating": ([], span(0.5, 9.5))}),
    "eating__TqWMLLw4sSk": (0.5, 1, 10, {"eating": ([1.5, 2.5, 4.5, 5.5, 6.5, 7.5],
                                                    [0.5, 3.5, 8.5, 9.5])}),
    "eating__U3E3RfGX7Mw": (0.5, 1, 10, {"eating": ([4.5, 9.5], [])}),
    "distracted__w2UMLnUC9hA": (0.5, 1, 15, {}),
    "distracted__yJGPzDK6lgA": (0.5, 1, 10, {"phone": ([], [3.5, 4.5, 5.5])}),
    "distracted__ypfYJoolcBE": (0.5, 1, 10, {}),
    "drowsy__U1usU44yeYc": (0.5, 1, 10, {}),
    "drowsy__q7-u5Ciqws0": (0.5, 1, 16, {}),
    "noseatbelt__lyW1BAd5Mnk": (0.5, 1, 16, {}),
    "normal__B3KqwpO4KNs": (0.5, 6.037, 20, {}),
    "normal__YC50HeDETLc": (0.5, 4.693, 20, {}),
    "normal__fQF5dptcF60_b": (0.5, 6.108, 20, {}),
}

# Seatbelt and closed eyes: only frames listed here count, all others are skipped.
# clip: (positive seconds, negative seconds); "all" = every frame of the clip
BELT = {c: ("all", []) for c in (
    "drinking__B3KqwpO4KNs_b", "drinking__ER1Rfc78QU4_b", "eating__TqWMLLw4sSk", "normal__B3KqwpO4KNs",
    "normal__fQF5dptcF60_b", "distracted__w2UMLnUC9hA", "distracted__ypfYJoolcBE", "drowsy__q7-u5Ciqws0",
    "smoking__o_OgnOZx2co", "phone__joPV7nODH54")}
BELT["eating-noseatbelt__0YmDCBQOiKc"] = ([], "all")
BELT["noseatbelt__lyW1BAd5Mnk"] = ([9.5, 10.5], span(0.5, 7.5))
EYES = {"drowsy__q7-u5Ciqws0": (span(0.5, 8.5), [10.5])}
EYES.update({c: ([], "all") for c in ("normal__B3KqwpO4KNs", "normal__YC50HeDETLc", "normal__fQF5dptcF60_b")})


def near(second, listed):
    return any(abs(second - x) < 0.1 for x in listed)


def explicit(table, clip, key):
    positive, negative = table.get(clip, ([], []))
    if positive == "all" or near(key, positive):
        return 1
    return 0 if negative == "all" or near(key, negative) else None


# model class name -> our class
NAMES = {"Seatbelt": "seatbelt", "Drowsy": "drowsy", "PhoneUse": "phone", "Smoking": "smoking", "Drinking": "drinking", "Eating": "eating",
         "phone": "phone", "smoking": "smoking", "drinking": "drinking", "eating": "eating",
         "cell phone": "phone", "cup": "drinking", "bottle": "drinking"}


def frames():
    """Yield (clip, second, frame, {class: 1 positive, 0 negative, None skipped})."""
    for clip, (start, step, count, marks) in LABELS.items():
        cap = cv2.VideoCapture(os.path.join(ROOT, f"test_videos/driving/{clip}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        sampled = [start + step * i for i in range(count)]
        for positive, skipped in marks.values():  # a label on an unsampled second would be lost
            lost = [x for x in list(positive) + list(skipped) if not near(x, sampled)]
            assert not lost, (clip, lost)
        for i in range(count):
            t = start + step * i
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            b, g, r = frame.reshape(-1, 3).mean(axis=0)
            if r > 180 and g < 100 and b < 110:  # the red advert at the end of fleet videos
                continue
            key = round(t, 1)
            truth = {"seatbelt": explicit(BELT, clip, key), "drowsy": explicit(EYES, clip, key)}
            for c in ("phone", "smoking", "drinking", "eating"):
                positive, skipped = marks.get(c, ([], []))
                truth[c] = 1 if near(key, positive) else None if near(key, skipped) else 0
            yield clip, key, frame, truth


def scores(model, frame, stretch, device="mps"):
    """Highest confidence per class in one frame."""
    if stretch:  # the training exports were stretched to a square, not letterboxed
        frame = cv2.resize(frame, (640, 640))
    res = model.predict(frame, conf=0.1, imgsz=640, verbose=False, device=device)[0]
    best = {c: 0.0 for c in CLASSES}
    for cls, conf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        name = NAMES.get(model.names[int(cls)])
        if name:
            best[name] = max(best[name], conf)
    return best


def main():
    models = {"last.pt": os.path.join(ROOT, "models/last.pt"), "v3": os.path.join(ROOT, "models/behaviour_v3.pt")}
    models["coco"] = os.path.join(ROOT, "models/coco_yolo11s.pt")
    models = {k: YOLO(v) for k, v in models.items()}
    data = list(frames())
    print("frames:", len(data), {c: (sum(d[3][c] == 1 for d in data), sum(d[3][c] == 0 for d in data))
                                for c in CLASSES}, "(positive, negative)")
    out = {}
    for name, model in models.items():
        for stretch in (False, True):
            tag = f"{name} {'stretch' if stretch else 'normal'}"
            out[tag] = [scores(model, f, stretch) for _, _, f, _ in data]
    # same answer on CPU? (guards against a Mac GPU problem)
    sample = data[::12]
    diff = max(abs(scores(models["v3"], f, False)[c] - scores(models["v3"], f, False, "cpu")[c])
               for _, _, f, _ in sample for c in CLASSES)
    print(f"largest MPS/CPU confidence difference on {len(sample)} frames: {diff:.4f}")
    for conf in (0.25, 0.4, 0.6):
        print(f"\nconf >= {conf}: found/visible  (false alarms/frames without it)")
        print(f"{'':18s}" + "".join(f"{c:>20s}" for c in CLASSES))
        for tag, rows in out.items():
            line = f"{tag:18s}"
            for c in CLASSES:
                if (tag.startswith("coco") and c not in ("phone", "drinking")) or (tag.startswith("v3") and c in ("seatbelt", "drowsy")):
                    line += f"{'-':>20s}"
                    continue
                pos = [r[c] >= conf for r, d in zip(rows, data) if d[3][c] == 1]
                neg = [r[c] >= conf for r, d in zip(rows, data) if d[3][c] == 0]
                line += f"{f'{sum(pos)}/{len(pos)} ({sum(neg)}/{len(neg)})':>20s}"
            print(line)


if __name__ == "__main__":
    main()
