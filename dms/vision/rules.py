"""Turns what the models see (detector.Look) into alerts that last.

A behaviour only becomes an alert when it was there in most of the last seconds, so a
single wrong frame does nothing. Numbers were picked with tools/score_alerts.py.
"""
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    title: str
    seconds: float  # how far back to look
    share: float  # share of those frames that must show the behaviour
    sign: str = ""  # what in_frame calls the thing it waits for, when that is not the rule's own name
    email: bool = True  # whether this alert may be sent by email


RULES = {
    # Two levels of closed eyes: 3 seconds, then 6. One picture in five may miss them, so the
    # windows are longer: 80% of 3.75 s is 3 s, and 80% of 7.5 s is 6 s.
    "drowsy": Rule("Drowsiness", 3.75, 0.8, email=False),
    "asleep": Rule("Sleeping", 7.5, 0.8, sign="drowsy"),
    "phone": Rule("Phone use", 2, 0.6),
    "smoking": Rule("Smoking", 2, 0.5),
    "drinking": Rule("Drinking", 2, 0.5),
    "distracted": Rule("Looking away", 2, 0.7),
    "no_seatbelt": Rule("No seatbelt", 15, 1.0),
}
EYES, PHONE, SMOKING, DRINK, BELT = 0.5, 0.5, 0.5, 0.15, 0.25  # lowest confidence that counts
BLINK = 0.3  # MediaPipe must agree that the eyes are closed, when it finds the face
SHUT, SHUT_PITCH = 0.6, 10  # MediaPipe alone is enough when the eyes are this closed and the head is not bent down
YAW, PITCH, PITCH_ANY = 30, 20, 25  # degrees away from the driver's usual direction
USUAL_SECONDS, WARM_UP = 60, 3  # how the usual direction is learned
QUIET = 3  # an alert ends after this many seconds without the behaviour


def touch(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class HeadDirection:
    """Head direction compared with the driver's usual one, so the camera may sit anywhere."""

    def __init__(self):
        self.seen = []

    def away(self, look):
        if not look.face:
            return False
        yaw, pitch = look.face["yaw"], look.face["pitch"]
        self.seen = [s for s in self.seen if s[0] > look.second - USUAL_SECONDS] + [(look.second, yaw, pitch)]
        if pitch > PITCH_ANY:
            return True
        if look.second - self.seen[0][0] < WARM_UP:
            return False
        return (abs(yaw - statistics.median(s[1] for s in self.seen)) > YAW
                or pitch - statistics.median(s[2] for s in self.seen) > PITCH)


def in_frame(look, head_direction):
    """Which behaviours this single frame shows: {kind: (confidence, box)}."""
    def hits(label, lowest):
        return [(c, b) for c, b in look.hits.get(label, []) if c >= lowest]

    shown = {}
    eyes = hits("eyes closed", EYES)
    if eyes and (not look.face or look.face["blink"] >= BLINK):
        shown["drowsy"] = max(eyes)
    elif look.face and look.face["blink"] >= SHUT and look.face["pitch"] <= SHUT_PITCH:
        shown["drowsy"] = (look.face["blink"], look.face["box"])
    phones = hits("phone", PHONE)
    if phones:
        shown["phone"] = max(phones)
    # the smoking model also fires on a phone in the hand: there the phone wins if it is surer
    smokes = [(c, b) for c, b in hits("smoking", SMOKING) if not any(p >= c and touch(b, box) for p, box in phones)]
    if smokes:
        shown["smoking"] = max(smokes)
    # a parked bottle is not drinking: the cup has to reach the square around the head
    drinks = [(c, b) for c, b in hits("drink", DRINK) if look.head and touch(b, look.head)]
    if drinks:
        shown["drinking"] = max(drinks)
    if head_direction.away(look):
        shown["distracted"] = (1.0, look.face["box"])
    if look.driver and not hits("seatbelt", BELT):
        shown["no_seatbelt"] = (1.0, look.driver)
    return shown


@dataclass
class Alert:
    kind: str
    start: float
    end: float
    confidence: float

    @property
    def title(self):
        return RULES[self.kind].title


class Monitor:
    """Feed it one Look after another. `active` holds the alerts that are on right now."""

    def __init__(self, kinds=RULES):
        self.kinds = list(kinds)
        self.head_direction = HeadDirection()
        self.recent = {kind: [] for kind in self.kinds}
        self.active = {}
        self.begin = None
        self.shown = {}  # what the last frame showed, see in_frame
        self.level = {}  # how close each behaviour is to an alert, 0 to 1

    def update(self, look):
        """Return (alerts that started, alerts that ended) with this frame."""
        if self.begin is None:
            self.begin = look.second
        self.shown = shown = in_frame(look, self.head_direction)
        now = look.second
        started, ended = [], []
        for kind in self.kinds:
            rule = RULES[kind]
            sign = rule.sign or kind
            recent = [r for r in self.recent[kind] if r[0] > now - rule.seconds] + [(now, shown[sign][0] if sign in shown else 0)]
            self.recent[kind] = recent
            hits = [c for _, c in recent if c]
            # enough time and enough frames, also when a busy computer manages only 2 a second
            ready = now - self.begin >= 0.8 * rule.seconds and len(recent) >= 3
            on = ready and len(hits) >= rule.share * len(recent)
            waited = min(1, (now - self.begin) / (0.8 * rule.seconds))
            self.level[kind] = min(1, len(hits) / (rule.share * len(recent))) * waited
            alert = self.active.get(kind)
            if on and alert:
                alert.end, alert.confidence = now, max(alert.confidence, max(hits))
            elif on:
                alert = Alert(kind, recent[0][0], now, max(hits))
                self.active[kind] = alert
                started.append(alert)
            elif alert and now - alert.end > QUIET:
                ended.append(self.active.pop(kind))
        return started, ended

    def finish(self):
        """The video is over: close what is still on."""
        ended, self.active = list(self.active.values()), {}
        return ended
