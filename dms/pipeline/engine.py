"""Holds the models and works through the uploaded videos in the background."""
import logging
import queue
import threading

import numpy as np

from ..services import store
from .video import check_video

log = logging.getLogger("dms")


class Engine:
    """One set of models for everybody: only one frame is looked at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.detector = None
        self.jobs = queue.Queue()

    def start(self):
        for trip in store.rows("SELECT id FROM trips WHERE source = 'upload' AND status IN ('queued', 'working')"):
            self.jobs.put(trip["id"])  # left over from the last run
        threading.Thread(target=self._work, daemon=True).start()

    def look(self, frame, second):
        with self.lock:
            if self.detector is None:
                from ..vision.detector import Detector  # slow to import, so the pages open at once
                self.detector = Detector()
            return self.detector.look(frame, second)

    def _work(self):
        try:
            self.look(np.zeros((360, 640, 3), np.uint8), 0)  # load the models before the first job
        except Exception:
            log.exception("the models could not be loaded")
        while True:
            trip_id = self.jobs.get()
            try:
                check_video(self, trip_id)
            except Exception as problem:
                log.exception("trip %s failed", trip_id)
                store.set_trip(trip_id, status="failed", error=str(problem) or type(problem).__name__)
            finally:
                store.erase_if_deleted(trip_id)
