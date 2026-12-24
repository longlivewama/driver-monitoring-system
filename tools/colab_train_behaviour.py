# Driver behaviour detector: phone, smoking, drinking, eating (runs in Colab, GPU).
# Eyes and seatbelt stay with last.pt. The local test clips are never used here.
import glob
import hashlib
import os
import random
import re
import shutil
import subprocess
import sys

subprocess.run("pip -q install ultralytics roboflow", shell=True, check=True)

import cv2
import numpy as np
import yaml
from google.colab import userdata
from roboflow import Roboflow
from ultralytics import YOLO

random.seed(0)

CLASSES = ["phone", "smoking", "drinking", "eating"]
SOURCES = [  # in-car datasets, CC BY 4.0
    ("asu-b6mtv", "mobile-detection-l2iov"),
    ("driver-bwxvj", "seatbelt-s3wpw"),
    ("university-exrks", "abnormal-driver-behaviour"),
]
# Saved on the Colab disk (no Drive access needed): download best.pt when training ends.
RUNS, NAME = "/content/runs", "behaviour_v4"
OUT = "/content/behaviour"


SAMPLES = []


def map_class(name):
    n = name.lower()
    if "belt" in n:  # "seatbelt" contains "eat"
        return None
    for key, words in (("phone", ("phone", "mobile")), ("smoking", ("smok", "cigar")),
                       ("drinking", ("drink",)), ("eating", ("eat",))):
        if any(w in n for w in words):
            return CLASSES.index(key)
    return None  # anything else is dropped


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16))
    return (g[:, 1:] > g[:, :-1]).tobytes()


def group_key(source, stem):
    """Keep neighbouring frames of one recording on the same side of the split."""
    base = re.sub(r"_(jpg|png|jpeg)$", "", stem.split(".rf.")[0])
    m = re.match(r"^(.*?)(\d+)\D*$", base)
    return f"{source}:{m.group(1)}{int(m.group(2)) // 200}" if m else f"{source}:{base}"


def pick_version(versions):
    """Prefer colour images with no baked-in augmentation: the newest version is often neither."""
    def info(v):
        return str(getattr(v, "preprocessing", "")).lower(), str(getattr(v, "augmentation", "")).lower()

    def score(v):
        pre, aug = info(v)
        turned = any(w in aug for w in ("'90'", "rotate", "vertical", "mosaic", "grayscale"))
        # upright first, then not a tiny early version, then colour (IR cameras are grey anyway)
        return (not turned, getattr(v, "images", 0) > 500, "grayscale" not in pre,
                aug in ("", "{}", "none"), getattr(v, "images", 0))

    for v in versions:
        print("  version", v.version, "images", getattr(v, "images", "?"), "pre", info(v)[0], "aug", info(v)[1])
    best = max(versions, key=score)
    print("  -> using version", best.version)
    return best


ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]


def turn_box(row, k):
    """Move one YOLO box along with its image when the image is rotated by ROTATIONS[k]."""
    c, *v = row.split()
    x, y, w, h = map(float, v)
    x, y, w, h = [(x, y, w, h), (1 - y, x, h, w), (1 - x, 1 - y, w, h), (y, 1 - x, h, w)][k]
    return f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def upright(pose, img, rows):
    """Some exports have baked-in 90/180 degree turns: pick the turn that puts the head above the shoulders."""
    turned = [img if r is None else cv2.rotate(img, r) for r in ROTATIONS]
    scores = []
    for res in pose.predict(turned, imgsz=320, conf=0.25, verbose=False):
        best = 0.0
        if res.keypoints is not None and res.keypoints.conf is not None:
            for conf, xy, kc in zip(res.boxes.conf.tolist(), res.keypoints.xy.cpu().numpy(),
                                    res.keypoints.conf.cpu().numpy()):
                head = [xy[i] for i in range(5) if kc[i] > 0.5]
                shoulders = [xy[i] for i in (5, 6) if kc[i] > 0.5]
                if head and shoulders:
                    down = np.mean(shoulders, axis=0) - np.mean(head, axis=0)
                    best = max(best, conf * float(down[1]) / (float(np.linalg.norm(down)) + 1e-6))
        scores.append(best)
    k = int(np.argmax(scores))
    if scores[k] <= scores[0] * 1.15:  # leave the image alone unless a turn is clearly better
        k = 0
    return turned[k], [turn_box(r, k) for r in rows], k


def is_grey(img):
    small = cv2.resize(img, (64, 64)).astype(int)
    return np.abs(small[..., 0] - small[..., 2]).mean() < 3


def show_sample(rows_per_source=2, cols=6, size=200):
    """Draw random training images with their boxes so they can be checked by eye."""
    from IPython.display import Image, display
    sheet = []
    for _, project in SOURCES:
        picks = [p for p, src in SAMPLES if src == project]
        random.shuffle(picks)
        tiles = []
        for path in picks[: rows_per_source * cols]:
            img = cv2.imread(path)
            h, w = img.shape[:2]
            for line in open(path.replace("/images/", "/labels/")[:-4] + ".txt"):
                c, x, y, bw, bh = line.split()
                x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
                cv2.rectangle(img, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)), (0, 255, 0), 3)
                cv2.putText(img, CLASSES[int(c)], (int(x - bw / 2), int(y - bh / 2) - 4), 0, 1, (0, 255, 0), 2)
            tiles.append(cv2.resize(img, (size, size)))
        tiles += [np.zeros((size, size, 3), np.uint8)] * (rows_per_source * cols - len(tiles))
        sheet += [np.hstack(tiles[i * cols:(i + 1) * cols]) for i in range(rows_per_source)]
    cv2.imwrite("/content/sample.jpg", np.vstack(sheet))
    display(Image("/content/sample.jpg"))


def build():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree("/content/raw", ignore_errors=True)
    rf = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))
    seen_names, seen_hashes, items = set(), set(), []
    for workspace, project in SOURCES:
        versions = rf.workspace(workspace).project(project).versions()
        ds = pick_version(versions).download("yolov11", location=f"/content/raw/{project}")
        names = yaml.safe_load(open(f"{ds.location}/data.yaml"))["names"]
        names = list(names.values()) if isinstance(names, dict) else names
        print(project, {n: None if map_class(n) is None else CLASSES[map_class(n)] for n in names})
        for img_path in sorted(glob.glob(f"{ds.location}/*/images/*")):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            source_name = stem.split(".rf.")[0]
            if source_name in seen_names:  # augmented copy of an image already taken
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            h = dhash(img)
            if h in seen_hashes:
                continue
            seen_names.add(source_name)
            seen_hashes.add(h)
            label = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            rows = []
            for line in open(label) if os.path.exists(label) else []:
                parts = line.split()
                cls = map_class(names[int(parts[0])]) if parts else None
                if cls is None:
                    continue
                v = [float(x) for x in parts[1:]]
                if len(v) > 4:  # polygon -> box
                    xs, ys = v[0::2], v[1::2]
                    v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                         max(xs) - min(xs), max(ys) - min(ys)]
                rows.append(f"{cls} " + " ".join(f"{x:.6f}" for x in v))
            items.append((img_path, rows, group_key(project, stem)))
        mine = [i for i in items if i[2].startswith(project + ":")]
        print(project, "kept", len(mine), "grey", sum(is_grey(cv2.imread(i[0])) for i in mine[::20]), "of", len(mine[::20]))
    positives = [i for i in items if i[1]]
    negatives = [i for i in items if not i[1]]
    random.shuffle(negatives)
    items = positives + negatives[: len(positives) // 10]

    counts = {s: [0] * len(CLASSES) for s in ("train", "val")}
    total = {"train": 0, "val": 0}
    for split in counts:
        os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)
    pose, fixed = YOLO("yolo11n-pose.pt"), {}
    for n, (img_path, rows, key) in enumerate(items):
        split = "val" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0 else "train"
        img, rows, k = upright(pose, cv2.imread(img_path), rows)
        source = key.split(":")[0]
        fixed[source] = fixed.get(source, 0) + (k != 0)
        if split == "train" and random.random() < 0.15:  # imitate night / IR cameras
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(f"{OUT}/{split}/images/{n}.jpg", img)
        open(f"{OUT}/{split}/labels/{n}.txt", "w").write("\n".join(rows))
        total[split] += 1
        if split == "train" and rows:
            SAMPLES.append((f"{OUT}/{split}/images/{n}.jpg", key.split(":")[0]))
        for r in rows:
            counts[split][int(r.split()[0])] += 1
    print("turned upright", fixed)
    print("images", total, "boxes", {s: dict(zip(CLASSES, c)) for s, c in counts.items()})
    yaml.safe_dump({"path": OUT, "train": "train/images", "val": "val/images", "names": CLASSES},
                   open(f"{OUT}/data.yaml", "w"))


last = f"{RUNS}/{NAME}/weights/last.pt"
if sys.argv[1:] == ["check"]:  # build the data and look at it before spending GPU time
    build()
    show_sample()
elif os.path.exists(last):
    YOLO(last).train(resume=True)
else:
    if not os.path.exists(f"{OUT}/data.yaml"):
        build()
    YOLO("yolo11s.pt").train(data=f"{OUT}/data.yaml", epochs=40, imgsz=640, batch=32, patience=10,
                             save_period=5, degrees=5, scale=0.6, translate=0.15,
                             project=RUNS, name=NAME, exist_ok=True)
    print("DONE", f"{RUNS}/{NAME}/weights/best.pt")
