"""Email alerts through the mail server named in .env.

Every email is also kept in data/outbox, so it can be read in Settings. While no mail server is
set that is all that happens (practice mode): nothing leaves this computer.
"""
import os
import smtplib
import ssl
import threading
from email import message_from_bytes, policy
from email.message import EmailMessage

from .. import config
from ..vision.rules import RULES
from . import store

PRACTICE = "practice"  # written instead of an error when there is no mail server


def server():
    return os.environ.get("SMTP_HOST", "")


def compose(to, subject, text, picture=None):
    message = EmailMessage()
    message["Subject"], message["To"] = subject, to
    message["From"] = os.environ.get("SMTP_FROM") or os.environ.get("SMTP_USER") or "driver-monitoring@localhost"
    message.set_content(text)
    if picture and picture.exists():
        message.add_attachment(picture.read_bytes(), maintype="image", subtype="jpeg", filename="alert.jpg")
    return message


def send(to, subject, text, picture=None):
    message = compose(to, subject, text, picture)
    host, mode = server(), os.environ.get("SMTP_SECURITY", "starttls")
    port = int(os.environ.get("SMTP_PORT") or {"ssl": 465, "none": 25}.get(mode, 587))
    if mode == "ssl":
        link = smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context())
    else:
        link = smtplib.SMTP(host, port, timeout=15)
    with link:
        if mode == "starttls":
            link.starttls(context=ssl.create_default_context())
        if os.environ.get("SMTP_USER") and mode != "none":
            link.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
        link.send_message(message)


def send_and_log(user, subject, text, picture=None, trip_id=0):
    """Return the error text, or None when the mail server took the email (or in practice mode)."""
    error, message = None, None
    try:
        message = compose(user["email"], subject, text, picture)
        if server():
            send(user["email"], subject, text, picture)
        else:
            error = PRACTICE
    except (OSError, smtplib.SMTPException, RuntimeError, ValueError) as problem:
        error = str(problem) or type(problem).__name__
    mail_id = store.run("INSERT INTO mails (user_id, subject, error, created_at) VALUES (?, ?, ?, ?)",
                        user["id"], subject, error, store.now())
    if message:  # a copy to read in Settings; it is erased together with its trip
        (config.DATA / "outbox").mkdir(exist_ok=True)
        (config.DATA / "outbox" / f"{trip_id}-{mail_id}.eml").write_bytes(bytes(message))
    return None if error == PRACTICE else error


def copy_of(mail_id):
    """The kept email, or None."""
    path = next((config.DATA / "outbox").glob(f"*-{mail_id}.eml"), None)
    return message_from_bytes(path.read_bytes(), policy=policy.default) if path else None


def later(*args):
    threading.Thread(target=send_and_log, args=args, daemon=True).start()


def wants(user, kind):
    return bool(user["mail_on"]) and RULES[kind].email and kind in user["mail_kinds"].split()


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def about_live(user, alert, alert_id, trip_id):
    title = RULES[alert.kind].title
    later(user, f"Driver alert: {title}",
          f"{title} was detected on the live camera at {store.now().replace('T', ' ')}.\n",
          config.SHOTS / f"{alert_id}.jpg", trip_id)


def about_video(user, trip):
    """One email for the whole video, not one per alert."""
    found = [a for a in store.alerts_of(trip["id"]) if wants(user, a["kind"])]
    if found:
        lines = [f"  {clock(a['start'])}  {RULES[a['kind']].title}" for a in found]
        later(user, f"{len(found)} alert{'s' if len(found) != 1 else ''} in {trip['name']}",
              f"Alerts in \"{trip['name']}\":\n\n" + "\n".join(lines) + "\n", config.SHOTS / f"{found[0]['id']}.jpg", trip["id"])
