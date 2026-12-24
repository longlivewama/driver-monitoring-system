import pytest

from dms.vision.detector import Look, driver_area, to_frame
from dms.vision.rules import Monitor

DRIVER, HEAD, BELT = (0.3, 0.1, 0.8, 1.0), (0.4, 0.1, 0.7, 0.5), (0.95, (0.4, 0.5, 0.6, 0.9))
AT_FACE, AWAY = (0.5, 0.3, 0.6, 0.5), (0.0, 0.8, 0.1, 1.0)
EYE = (0.5, 0.2, 0.53, 0.22)


def look(t, yaw=0, pitch=0, blink=0.4, face=True, belt=True, driver=True, **hits):
    seen = {label.replace("_", " "): [hit] for label, hit in hits.items()}
    if belt:
        seen["seatbelt"] = [BELT]
    return Look(second=t, driver=DRIVER if driver else None, head=HEAD, hits=seen,
                face={"box": HEAD, "yaw": yaw, "pitch": pitch, "blink": blink, "down": 0} if face else None)


def play(seconds, make, fps=5):
    """Return the kinds that became alerts, with the time."""
    monitor, found = Monitor(), []
    for i in range(int(seconds * fps)):
        for alert in monitor.update(make(i / fps))[0]:
            found.append((alert.kind, i / fps))
    return found


def kinds(*args, **kw):
    return [k for k, _ in play(*args, **kw)]


def test_nothing_to_report():
    assert kinds(30, look) == []


@pytest.mark.parametrize("kind, hits", [
    ("phone", {"phone": (0.6, AT_FACE)}), ("smoking", {"smoking": (0.7, AT_FACE)}),
    ("drinking", {"drink": (0.3, AT_FACE)}), ("drowsy", {"eyes_closed": (0.8, EYE)})])
def test_one_frame_is_ignored_and_a_long_one_is_one_alert(kind, hits):
    assert kinds(20, lambda t: look(t, **(hits if t == 5 else {}))) == []
    found = play(20, lambda t: look(t, **(hits if t >= 5 else {})))
    assert [k for k, _ in found] == [kind] + (["asleep"] if kind == "drowsy" else [])  # closed eyes have two levels
    earliest, latest = (7.8, 8.4) if kind == "drowsy" else (5.8, 7)  # closed eyes wait 3 seconds, the rest 1 to 2
    assert earliest <= found[0][1] <= latest


def test_a_parked_bottle_is_not_drinking():
    assert kinds(10, lambda t: look(t, drink=(0.9, AWAY))) == []


def test_a_surer_phone_wins_over_smoking_in_the_same_place():
    assert kinds(10, lambda t: look(t, phone=(0.8, AT_FACE), smoking=(0.6, AT_FACE))) == ["phone"]
    assert sorted(kinds(10, lambda t: look(t, phone=(0.55, AT_FACE), smoking=(0.6, AT_FACE)))) == ["phone", "smoking"]


def test_open_eyes_in_the_face_model_cancel_drowsiness():
    assert kinds(10, lambda t: look(t, blink=0.1, eyes_closed=(0.8, EYE))) == []
    assert kinds(10, lambda t: look(t, face=False, eyes_closed=(0.8, EYE))) == ["drowsy", "asleep"]


def test_looking_away_is_measured_from_the_usual_direction():
    assert kinds(20, lambda t: look(t, yaw=-40)) == []  # the camera sits at the side
    assert kinds(20, lambda t: look(t, yaw=-40 if t < 10 else 0)) == ["distracted"]
    assert kinds(20, lambda t: look(t, yaw=40 if 10 <= t < 11 else 0)) == []  # a mirror check
    assert kinds(20, lambda t: look(t, pitch=30 if t >= 10 else 0)) == ["distracted"]


def test_no_seatbelt_needs_a_driver_and_15_seconds():
    assert kinds(11, lambda t: look(t, belt=False)) == []
    assert kinds(20, lambda t: look(t, belt=False)) == ["no_seatbelt"]
    assert kinds(20, lambda t: look(t, belt=False, driver=False)) == []
    assert kinds(30, lambda t: look(t, belt=t % 8 == 0)) == []  # seen now and then


def test_an_alert_ends_after_a_quiet_time_and_can_come_back():
    monitor, ended = Monitor(), []
    for i in range(150):
        t = i / 5
        on = 5 <= t < 10 or 20 <= t < 25
        ended += monitor.update(look(t, **({"phone": (0.6, AT_FACE)} if on else {})))[1]
    assert [(a.kind, round(a.start), round(a.end)) for a in ended] == [("phone", 4, 11), ("phone", 19, 26)]
    assert monitor.finish() == []


def test_works_when_the_computer_is_slow():
    assert kinds(20, lambda t: look(t, eyes_closed=(0.8, EYE)), fps=2) == ["drowsy", "asleep"]


def test_a_box_from_the_zoomed_picture_lands_in_the_right_place():
    area = driver_area((400, 100, 800, 700), 1000, 720)
    assert area == (340, 40, 860, 720)  # room around the driver, but not outside the frame
    whole = to_frame(area, 1000, 720)
    assert whole((0, 0, 1, 1)) == pytest.approx((0.34, 40 / 720, 0.86, 1))
    assert whole((0.5, 0.5, 0.6, 0.6))[:2] == pytest.approx((0.6, 380 / 720))


def test_very_closed_eyes_are_enough_when_the_head_is_up():
    assert kinds(10, lambda t: look(t, blink=0.8)) == ["drowsy", "asleep"]
    assert kinds(10, lambda t: look(t, blink=0.8, pitch=15)) == []  # looking down closes the lids too


def test_the_live_page_is_told_how_close_an_alert_is():
    monitor = Monitor()
    for i in range(20):
        monitor.update(look(i / 5, phone=(0.6, AT_FACE)) if i >= 15 else look(i / 5))
    assert 0 < monitor.level["phone"] <= 1 and monitor.level["smoking"] == 0


@pytest.mark.parametrize("closed_for, expected", [
    (2.5, []), (4, [("drowsy", 3)]), (8, [("drowsy", 3), ("asleep", 6)])])
def test_drowsiness_after_3_seconds_and_sleeping_after_6(closed_for, expected):
    found = play(20, lambda t: look(t, **({"eyes_closed": (0.8, EYE)} if 5 <= t < 5 + closed_for else {})))
    assert [(kind, round(t - 5)) for kind, t in found] == expected


def test_blinking_never_makes_a_driver_drowsy():
    assert kinds(30, lambda t: look(t, **({"eyes_closed": (0.8, EYE)} if t % 2 < 0.4 else {}))) == []
