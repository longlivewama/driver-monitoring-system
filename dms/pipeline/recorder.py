"""Takes the frames of one trip through the detector and the rules, and saves the alerts."""
import cv2

from .. import config
from ..services import store
from ..vision.rules import RULES, Monitor

RED = (60, 60, 235)


class Recorder:
    """Watches one trip: turns frames into alerts, with a picture of each."""

    def __init__(self, engine, trip_id):
        self.engine, self.trip_id = engine, trip_id
        self.monitor, self.ids, self.second = Monitor(), {}, 0

    def add(self, frame, second):
        """Return the (alert, id) pairs that started with this frame."""
        self.second = second
        self.look = self.engine.look(frame, second)
        started, ended = self.monitor.update(self.look)
        for alert in ended:
            store.close_alert(self.ids.pop(alert.kind), alert)
        for alert in started:
            self.ids[alert.kind] = store.add_alert(self.trip_id, alert)
            self._picture(frame, alert.kind)
        return [(alert, self.ids[alert.kind]) for alert in started]

    def _picture(self, frame, kind):
        h, w = frame.shape[:2]
        scale = min(1, 960 / max(h, w))
        picture = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = picture.shape[:2]
        sign = RULES[kind].sign or kind
        if sign in self.monitor.shown:
            x1, y1, x2, y2 = self.monitor.shown[sign][1]
            cv2.rectangle(picture, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), RED, max(2, w // 300))
        cv2.imwrite(str(config.SHOTS / f"{self.ids[kind]}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def state(self):
        """What to draw on top of the picture."""
        return {"boxes": [[kind, round(conf, 2), *(round(v, 4) for v in box)]
                          for kind, (conf, box) in self.monitor.shown.items() if kind != "no_seatbelt"],
                "on": list(self.monitor.active)}

    def close(self):
        for alert in self.monitor.finish():
            store.close_alert(self.ids.pop(alert.kind), alert)
