"""Check the alerts the app raises (dms/vision/rules.py) against what is really in the videos.

Usage: python tools/score_alerts.py          the clips in test_videos/driving and rejected
       python tools/score_alerts.py own      your own clips in test_videos/own
       add "fresh" after changing dms/vision/detector.py, to look at the videos again

What the models see is saved in results/looks, so trying another rule takes seconds.
"""
import glob
import multiprocessing
import os
import pickle
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dms.vision import rules  # noqa: E402

FPS = 5  # frames looked at per second, the same as the app
ALL = [(0, 9999)]
# When each behaviour is really there (seconds), checked by eye on 2026-12-23/24.
TRUE = {
    "drowsy": {"drowsy__q7-u5Ciqws0": [(0, 10)]},
    "asleep": {"drowsy__q7-u5Ciqws0": [(0, 10)]},
    "phone": {
        "phone__PIBJLqJXEfM": ALL, "phone__kBA8WgPkiDU": [(0, 6)], "phone__omYyfbOQoZo": [(0, 9)],
        "phone__joPV7nODH54": [(0, 12)], "smoking-phone__ID7mcIFKAwc": [(0, 8)],
        "drinking__B3KqwpO4KNs_b": [(62, 86)], "phone_call_5834561": ALL, "phone_call_6637301": ALL,
        "phone_in_hands_5043939": ALL, "v7GuUYrUM3w": [(0, 40)], "bMCEtsjq0xw": [(20, 40)]},
    "smoking": {
        "smoking__K1C1PUoplfA": ALL, "smoking__o_OgnOZx2co": ALL, "smoking-phone__ID7mcIFKAwc": [(0, 6)],
        "smoking_cigarette_9531462": ALL, "smoking_cigar_34279538": ALL},
    "drinking": {
        "drinking__B3KqwpO4KNs_b": [(30, 39), (62, 88), (110, 118)],
        "drinking__ER1Rfc78QU4_b": [(0, 2), (67, 73), (110, 122)],
        "drinking_eating_8387579": ALL, "v7GuUYrUM3w": [(40, 50)]},
    # only clips long enough for the 15 second rule
    "no_seatbelt": {c: ALL for c in (
        "eating-noseatbelt__0YmDCBQOiKc", "smoking__K1C1PUoplfA", "bMCEtsjq0xw", "normal_driver_4281278",
        "phone_call_6637301", "phone_in_hands_5043939", "looking_around_6685042",
        "smoking_cigarette_9531462", "drinking_eating_8387579")},
}
detector = None


def look_at(path):
    """What the models see in one video, FPS times a second."""
    global detector
    if detector is None:
        from dms.vision.detector import Detector
        detector = Detector()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step, index, looks = max(1, round(fps / FPS)), 0, []
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            b, g, r = frame.reshape(-1, 3).mean(axis=0)
            if not (r > 180 and g < 100 and b < 110):  # the red advert at the end of fleet videos
                looks.append(detector.look(frame, index / fps))
        index += 1
    return looks


def load(paths, fresh):
    os.makedirs(os.path.join(ROOT, "results/looks"), exist_ok=True)
    saved = {p: os.path.join(ROOT, "results/looks", os.path.splitext(os.path.basename(p))[0] + ".pkl") for p in paths}
    todo = [p for p in paths if fresh or not os.path.exists(saved[p])
            or os.path.getmtime(saved[p]) < os.path.getmtime(p)]
    if todo:
        print(f"looking at {len(todo)} videos...")
        with multiprocessing.get_context("spawn").Pool(min(3, len(todo))) as pool:
            for path, looks in zip(todo, pool.imap(look_at, todo)):
                with open(saved[path], "wb") as f:
                    pickle.dump(looks, f)
    return {os.path.splitext(os.path.basename(p))[0]: pickle.load(open(saved[p], "rb")) for p in paths}


def alerts(looks):
    monitor, found = rules.Monitor(), []
    for look in looks:
        for alert in monitor.update(look)[0]:
            found.append((alert.kind, round(look.second, 1)))
    return found


def score_known(fresh):
    folders = {f: sorted(glob.glob(os.path.join(ROOT, "test_videos", f, "*.mp4"))) for f in ("driving", "rejected")}
    clips = load(folders["driving"] + folders["rejected"], fresh)
    driving = {os.path.basename(p)[:-4] for p in folders["driving"]}
    raised = {clip: alerts(looks) for clip, looks in clips.items()}
    minutes = {f: sum(len(v) for c, v in clips.items() if (c in driving) == (f == "driving")) / FPS / 60
               for f in folders}
    print(f"real driving {minutes['driving']:.1f} min, extra clips {minutes['rejected']:.1f} min\n")
    for kind, rule in rules.RULES.items():
        starts = [(c, s) for c, found in raised.items() for k, s in found if k == kind]
        if kind not in TRUE:
            print(f"{rule.title:13s} {len(starts)} alerts, judge by eye: {starts}\n")
            continue
        right = [(c, s) for c, s in starts if any(a <= s <= b + 2 for a, b in TRUE[kind].get(c, []))]
        wrong = [x for x in starts if x not in right]
        caught = {c for c, _ in right}
        print(f"{rule.title:13s} caught in {len(caught)} of {len(TRUE[kind])} clips   false alerts: "
              f"{sum(c in driving for c, _ in wrong)} driving, {sum(c not in driving for c, _ in wrong)} extra")
        print(f"              missed {sorted(set(TRUE[kind]) - caught)}\n              false  {wrong}\n")


def score_own(fresh):
    """The behaviour is the first word of the file name: phone_1.mov, normal_2.mp4 ..."""
    paths = sorted(p for p in glob.glob(os.path.join(ROOT, "test_videos/own/*"))
                   if p.lower().endswith((".mp4", ".mov", ".m4v", ".webm", ".avi")))
    if not paths:
        return print("No videos yet. How to film them: test_videos/own/README.md")
    names = {k.replace("_", ""): k for k in rules.RULES} | {"normal": None}
    good = 0
    for clip, looks in load(paths, fresh).items():
        word = clip.lower().split("_")[0].replace("-", "")
        if word not in names:
            print(f"??    {clip}: start the name with one of {sorted(names)}")
            continue
        found, want = alerts(looks), names[word]
        kinds = {k for k, _ in found}
        ok = want in kinds if want else not kinds
        good += ok
        other = [f"{rules.RULES[k].title} at {s}s" for k, s in found if k != want]
        first = next((s for k, s in found if k == want), None)
        print(f"{'OK   ' if ok else 'WRONG'} {clip:28s} "
              + (f"{'alert at ' + str(first) + 's' if first is not None else 'no alert'}" if want else "")
              + (f"   also: {', '.join(other)}" if other else ""))
    print(f"\n{good} of {len(paths)} right")


if __name__ == "__main__":
    (score_own if "own" in sys.argv else score_known)("fresh" in sys.argv)
