"""Live camera sessions."""
import threading
import time

from .. import config
from ..services import mailer, store
from .recorder import Recorder


class Live:
    """One live camera session. The pictures come from the browser, one at a time."""

    def __init__(self, engine, user_id):
        self.user_id = user_id
        self.trip_id = store.add_trip(user_id, "Live " + store.now().replace("T", " ")[:16], "live")
        self.recorder, self.mailed = Recorder(engine, self.trip_id), {}
        self.begin = self.last = time.monotonic()
        self.lock, self.closed = threading.Lock(), False

    def add(self, frame):
        """Return what to show, or None when the session is over."""
        with self.lock:
            if self.closed:
                return None
            self.last = time.monotonic()
            second = self.last - self.begin
            started = self.recorder.add(frame, second)
            user = store.one("SELECT * FROM users WHERE id = ?", self.user_id)  # settings may have changed
            for alert, alert_id in started:
                if mailer.wants(user, alert.kind) and second - self.mailed.get(alert.kind, -1e9) > config.MAIL_PAUSE:
                    self.mailed[alert.kind] = second
                    mailer.about_live(user, alert, alert_id, self.trip_id)
            seen = self.recorder.look
            return self.recorder.state() | {
                "level": {kind: round(value, 2) for kind, value in self.recorder.monitor.level.items()},
                "sees": {"driver": seen.driver is not None, "face": seen.face is not None},
                "second": round(second, 1), "started": [
                {"id": i, "kind": a.kind, "title": a.title, "start": round(a.start, 1)} for a, i in started]}

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.recorder.close()
                store.set_trip(self.trip_id, status="done", progress=1, seconds=round(self.recorder.second, 1))
                store.erase_if_deleted(self.trip_id)


class LiveSessions:
    """The open live sessions. One that stops sending pictures is closed by itself."""

    def __init__(self, engine):
        self.engine, self.open = engine, {}

    def start(self, user_id):
        live = Live(self.engine, user_id)
        self.open[live.trip_id] = live
        self._check(live)
        return live.trip_id

    def get(self, trip_id, user_id):
        live = self.open.get(trip_id)
        return live if live and live.user_id == user_id else None

    def stop(self, trip_id):
        live = self.open.pop(trip_id, None)
        if live:
            live.close()

    def _check(self, live):
        if live.closed:
            return
        if time.monotonic() - live.last > config.LIVE_IDLE:
            return self.stop(live.trip_id)
        timer = threading.Timer(config.LIVE_IDLE + 1, self._check, [live])
        timer.daemon = True
        timer.start()
