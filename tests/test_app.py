"""The web app with a fake detector, so no model is loaded. Everything is kept in a temporary folder."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dms import config
from dms.pipeline.live import Live
from dms.services import mailer, store
from dms.vision.detector import Look
from dms.web import common
from dms.web.app import app
from dms.web.routes import account

PASSWORD = "only-for-tests"
FACE = (0.4, 0.2, 0.6, 0.5)


class PhoneAllTheTime:
    def look(self, frame, second=0.0):
        return Look(second=second, driver=(0.2, 0.1, 0.8, 1), head=FACE,
                    hits={"phone": [(0.9, FACE)], "seatbelt": [(0.9, FACE)]})


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name, value in {"DATA": tmp_path, "VIDEOS": tmp_path / "videos", "SHOTS": tmp_path / "shots", "TRACKS": tmp_path / "tracks"}.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.setattr(common.engine, "detector", PhoneAllTheTime())
    account.wrong.clear()
    with TestClient(app, base_url="http://localhost") as browser:
        yield browser


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(60):
        out.write(np.full((180, 320, 3), i * 4, np.uint8))
    out.release()
    return path.read_bytes()


def join(client, email="driver@example.com"):
    client.cookies.clear()
    return client.post("/signup", data={"email": email, "password": PASSWORD})


def send(client, body, name="my clip.mp4"):
    return client.post("/upload", content=body, headers={"X-File-Name": name})


def wait(client, trip):
    for _ in range(200):
        status = client.get(f"/trips/{trip}/status").json()["status"]
        if status not in ("queued", "working"):
            return status
        time.sleep(0.05)
    raise AssertionError("the video was never finished")


def picture():
    return cv2.imencode(".jpg", np.zeros((180, 320, 3), np.uint8))[1].tobytes()


def test_pages_need_a_sign_in(client):
    for path in ("/", "/live", "/alerts", "/settings", "/trips/1", "/shots/1.jpg"):
        assert client.get(path, headers={"accept": "text/html"}, follow_redirects=False).headers["location"] == "/login"
        assert client.get(path).status_code == 401
    assert send(client, b"x").status_code == 401


def test_account(client):
    assert join(client).url.path == "/"
    assert "already has an account" in join(client).text
    assert client.post("/signup", data={"email": "a@b.co", "password": "short"}).status_code == 400
    assert client.post("/signup", data={"email": "nonsense", "password": PASSWORD}).status_code == 400
    assert client.post("/login", data={"email": "driver@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/login", data={"email": " Driver@Example.com ", "password": PASSWORD}).url.path == "/"
    old = client.cookies[common.COOKIE]
    client.post("/logout")
    client.cookies.set(common.COOKIE, old)
    assert client.get("/").status_code == 401
    saved = store.one("SELECT * FROM users")
    assert PASSWORD not in saved["password"] and old not in [r["token"] for r in store.rows("SELECT token FROM sessions")]


def test_too_many_wrong_passwords(client):
    join(client)
    for _ in range(account.TRIES):
        client.post("/login", data={"email": "driver@example.com", "password": "wrong"})
    assert client.post("/login", data={"email": "driver@example.com", "password": PASSWORD}).status_code == 429


def test_other_websites_cannot_change_anything(client):
    join(client)
    assert client.post("/logout", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.post("/logout", headers={"Origin": "null"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/").status_code == 200


def test_video_from_upload_to_delete(client, video):
    join(client)
    trip = send(client, video, "my%20%3Cb%3Eclip.mp4").json()["trip"]
    assert wait(client, trip) == "done"
    page = client.get(f"/trips/{trip}").text
    assert "my &lt;b&gt;clip.mp4" in page and "Phone use" in page
    alerts = store.alerts_of(trip)
    assert [a["kind"] for a in alerts] == ["phone"] and alerts[0]["end"] > 5
    assert client.get(f"/shots/{alerts[0]['id']}.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"/trips/{trip}/video", headers={"Range": "bytes=0-9"}).status_code == 206
    track = client.get(f"/trips/{trip}/track").json()
    assert 25 <= len(track) <= 31 and track[-1][1]["on"] == ["phone"]
    assert "my &lt;b&gt;clip.mp4" in client.get("/alerts?kind=phone").text
    assert "Nothing here" in client.get("/alerts?kind=smoking").text

    join(client, "other@example.com")  # somebody else sees nothing of it
    for path in (f"/trips/{trip}", f"/trips/{trip}/video", f"/trips/{trip}/track", f"/shots/{alerts[0]['id']}.jpg"):
        assert client.get(path).status_code == 404
    assert client.post(f"/trips/{trip}/delete").status_code == 404

    client.post("/login", data={"email": "driver@example.com", "password": PASSWORD})
    assert client.post(f"/trips/{trip}/delete").status_code == 200
    assert client.get(f"/trips/{trip}").status_code == 404
    assert not store.rows("SELECT * FROM alerts")
    assert not [p for folder in (config.VIDEOS, config.SHOTS, config.TRACKS) for p in folder.iterdir()]


def test_delete_while_it_is_being_checked(client, video, monkeypatch):
    class Slow(PhoneAllTheTime):
        def look(self, *args):
            time.sleep(0.05)
            return super().look(*args)
    monkeypatch.setattr(common.engine, "detector", Slow())
    join(client)
    trip = send(client, video).json()["trip"]
    while not store.alerts_of(trip):
        time.sleep(0.02)
    client.post(f"/trips/{trip}/delete")
    assert client.get(f"/trips/{trip}").status_code == 404 and "my clip" not in client.get("/").text
    for _ in range(100):
        if not store.rows("SELECT * FROM trips"):
            break
        time.sleep(0.05)
    assert not store.rows("SELECT * FROM trips") and not list(config.VIDEOS.iterdir()) and not list(config.SHOTS.iterdir())


def test_bad_files(client, monkeypatch):
    join(client)
    assert send(client, b"hello", "notes.txt").status_code == 415
    assert send(client, b"").status_code == 400
    trip = send(client, b"this is not a video").json()["trip"]
    assert wait(client, trip) == "failed"
    assert "could not be checked" in client.get(f"/trips/{trip}").text
    monkeypatch.setattr(config, "MAX_UPLOAD", 10)
    before = len(list(config.VIDEOS.iterdir()))
    assert send(client, b"x" * 11).status_code == 413
    assert len(list(config.VIDEOS.iterdir())) == before


def test_live(client, monkeypatch):
    join(client)
    trip = client.post("/live/start").json()["trip"]
    live = common.lives.open[trip]
    states = []
    for i in range(20):
        live.begin = time.monotonic() - i / 5  # as if 1/5 second had passed
        states.append(client.post(f"/live/{trip}/frame", content=picture()).json())
    assert [s["title"] for state in states for s in state["started"]] == ["Phone use"]
    assert states[-1]["on"] == ["phone"] and states[-1]["boxes"][0][0] == "phone"
    assert client.post(f"/live/{trip}/frame", content=b"nonsense").status_code == 400
    mine = client.cookies[common.COOKIE]
    join(client, "other@example.com")
    assert client.post(f"/live/{trip}/frame", content=picture()).status_code == 410
    client.post(f"/live/{trip}/stop")
    assert not live.closed
    client.cookies.clear()
    client.cookies.set(common.COOKIE, mine)
    client.post(f"/live/{trip}/stop")
    assert store.get_trip(trip, 1)["status"] == "done"
    assert client.post(f"/live/{trip}/frame", content=picture()).status_code == 410
    assert "Phone use" in client.get(f"/trips/{trip}").text


def test_a_forgotten_live_session_closes_itself(client, monkeypatch):
    monkeypatch.setattr(config, "LIVE_IDLE", -0.9)
    join(client)
    trip = client.post("/live/start").json()["trip"]
    time.sleep(0.4)
    assert not common.lives.open and store.get_trip(trip, 1)["status"] == "done"


def test_email(client, video, monkeypatch):
    sent = []
    monkeypatch.setattr(mailer, "send", lambda *args: sent.append(args))
    join(client)
    assert client.post("/settings/test-email").json()["ok"] is True  # no mail server: kept, not sent
    assert not sent and store.one("SELECT error FROM mails")[0] == mailer.PRACTICE
    assert "Email alerts work." in client.get("/settings/mails/1").text
    monkeypatch.setenv("SMTP_HOST", "mail.example")
    wait(client, send(client, video).json()["trip"])
    assert not sent  # email is off until the user turns it on
    client.post("/settings", data={"mail_on": "true", "kinds": ["smoking"]})
    wait(client, send(client, video).json()["trip"])
    time.sleep(0.2)
    assert not sent  # this kind was not chosen
    client.post("/settings", data={"mail_on": "true", "kinds": ["phone", "nonsense"]})
    assert store.one("SELECT mail_kinds FROM users")[0] == "phone"
    wait(client, send(client, video, "trip.mp4").json()["trip"])
    time.sleep(0.2)
    (to, subject, text, shot), = sent
    assert (to, subject) == ("driver@example.com", "1 alert in trip.mp4") and "Phone use" in text and shot.exists()
    assert "1 alert in trip.mp4" in client.get("/settings").text


def test_live_emails_are_spaced_out(client, monkeypatch):
    sent = []
    monkeypatch.setattr(mailer, "about_live", lambda *args: sent.append(args))
    join(client)
    store.run("UPDATE users SET mail_on = 1")
    live = Live(common.engine, 1)
    frame = np.zeros((180, 320, 3), np.uint8)
    for i in range(300):  # a phone for 5 seconds, 5 seconds without, and so on
        live.begin = time.monotonic() - i / 5
        monkeypatch.setattr(common.engine, "look", lambda f, s, on=i // 25 % 2 == 0: PhoneAllTheTime().look(f, s) if on else Look(second=s))
        live.add(frame)
    assert len(store.alerts_of(live.trip_id)) > 3 and len(sent) == 1


def test_an_email_really_leaves(client, monkeypatch, tmp_path):
    """Talks to a tiny mail server on this computer, so nothing goes out."""
    import socket
    import threading
    from email import message_from_bytes
    door = socket.create_server(("127.0.0.1", 0))
    got = []

    def serve():
        link, _ = door.accept()
        with link, link.makefile("rwb", 0) as line:
            line.write(b"220 test\r\n")
            while word := line.readline().split(b" ")[0].strip().upper():
                if word == b"DATA":
                    line.write(b"354 go\r\n")
                    body = b""
                    while not body.endswith(b"\r\n.\r\n"):
                        body += line.readline()
                    got.append(message_from_bytes(body[:-3]))
                line.write(b"221 bye\r\n" if word == b"QUIT" else b"250 ok\r\n")
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    for name, value in {"SMTP_HOST": "127.0.0.1", "SMTP_PORT": str(door.getsockname()[1]),
                        "SMTP_SECURITY": "none", "SMTP_FROM": "app@example.com"}.items():
        monkeypatch.setenv(name, value)
    shot = tmp_path / "shot.jpg"
    shot.write_bytes(picture())
    join(client)
    user = store.one("SELECT * FROM users")
    assert mailer.send_and_log(user, "1 alert in رحلة.mp4", "Phone use\n", shot) is None
    thread.join(5)
    mail, = got
    assert mail["To"] == "driver@example.com" and mail["From"] == "app@example.com"
    assert [part.get_content_type() for part in mail.walk()][1:] == ["text/plain", "image/jpeg"]
    assert mailer.send_and_log(user, "bad\nsubject", "x")  # refused, and written down instead of crashing
    door.close()
    assert mailer.send_and_log(user, "nobody there", "x")
    assert [bool(r["error"]) for r in store.rows("SELECT error FROM mails ORDER BY id")] == [False, True, True]


def test_a_kept_email_is_private_and_goes_with_its_trip(client, tmp_path):
    join(client)
    user = store.one("SELECT * FROM users")
    trip = store.add_trip(user["id"], "clip", "upload")
    shot = tmp_path / "shot.jpg"
    shot.write_bytes(picture())
    mailer.send_and_log(user, "1 alert", "Phone use\n", shot, trip)
    assert client.get("/settings/mails/1/picture").headers["content-type"] == "image/jpeg"
    client.post("/logout")
    join(client, "other@example.com")
    assert client.get("/settings/mails/1").status_code == 404
    assert client.get("/settings/mails/1/picture").status_code == 404
    store.delete_trip(store.one("SELECT * FROM trips"))
    assert mailer.copy_of(1) is None


def test_only_the_sleeping_level_is_emailed(client):
    join(client)
    client.post("/settings", data={"mail_on": "true", "kinds": ["drowsy", "asleep"]})
    user = store.one("SELECT * FROM users")
    assert mailer.wants(user, "asleep") and not mailer.wants(user, "drowsy")
    page = client.get("/settings").text
    assert 'value="asleep"' in page and 'value="drowsy"' not in page
