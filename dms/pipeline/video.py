"""Checks one uploaded video from start to end."""
import json
import shutil
import subprocess
import time

import cv2

from .. import config
from ..services import mailer, store
from .recorder import Recorder


def playable(path):
    """Browsers cannot play every phone video: make an H.264 copy when needed and possible."""
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    codec = "".join(chr(code >> 8 * i & 255) for i in range(4)).lower()
    fine = path.suffix in (".mp4", ".m4v", ".webm") and codec in ("avc1", "h264", "vp80", "vp90", "vp09", "av01")
    if fine or not shutil.which("ffmpeg"):
        return path
    copy = path.with_name(path.stem + "_web.mp4")
    done = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                           "-vf", "scale='min(1280,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(copy)],
                          stdin=subprocess.DEVNULL)
    if done.returncode:
        copy.unlink(missing_ok=True)
        return path
    path.unlink()
    return copy


def check_video(engine, trip_id):
    trip = store.one("SELECT * FROM trips WHERE id = ?", trip_id)
    if not trip or not store.set_trip(trip_id, status="working", progress=0):
        return  # deleted while it was waiting
    store.run("DELETE FROM alerts WHERE trip_id = ?", trip_id)  # half a run before a restart
    path = config.VIDEOS / trip["file"]
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    length = max(cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps, 0.1)
    recorder, track, due, index, reported = Recorder(engine, trip_id), [], 0, 0, time.monotonic()
    while cap.grab():
        second = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 or index / fps  # phones record at an uneven rate
        index += 1
        if second < due:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        due = second + 1 / config.FPS - 0.5 / fps
        recorder.add(frame, second)
        track.append([round(second, 2), recorder.state()])
        if time.monotonic() - reported > 0.5:
            reported = time.monotonic()
            if not store.set_trip(trip_id, progress=min(0.99, second / length)):
                return  # deleted while we were working
    cap.release()
    if not track:
        raise ValueError("This file has no readable video in it.")
    recorder.close()
    path = playable(path)  # after the check: a compressed copy hides small things such as a phone
    (config.TRACKS / f"{trip_id}.json").write_text(json.dumps(track, separators=(",", ":")))
    if store.set_trip(trip_id, status="done", file=path.name, progress=1, seconds=round(max(length, recorder.second), 1)):
        mailer.about_video(store.one("SELECT * FROM users WHERE id = ?", trip["user_id"]), trip)
