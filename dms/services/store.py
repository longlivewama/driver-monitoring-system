"""SQLite: accounts, sign-ins, trips (a video or a live session) and their alerts."""
import hashlib
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from .. import config
from ..vision.rules import RULES

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, password TEXT NOT NULL, created_at TEXT NOT NULL,
    mail_on INTEGER NOT NULL DEFAULT 0, mail_kinds TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trips (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, name TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('upload', 'live')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'working', 'done', 'failed', 'deleted')),
    progress REAL NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0, file TEXT, error TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, trip_id INTEGER NOT NULL REFERENCES trips ON DELETE CASCADE, kind TEXT NOT NULL,
    start REAL NOT NULL, "end" REAL NOT NULL, confidence REAL NOT NULL);
CREATE TABLE IF NOT EXISTS mails (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, subject TEXT NOT NULL,
    error TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS trips_user ON trips (user_id, id);
CREATE INDEX IF NOT EXISTS alerts_trip ON alerts (trip_id, start);
"""
SIGN_IN_DAYS = 14
hasher = PasswordHasher()
NOBODY = hasher.hash(secrets.token_hex())  # checked when the email is unknown, so both cases take as long
local = threading.local()


def now():
    return datetime.now().isoformat(timespec="seconds")


def db():
    """One connection per thread."""
    path = str(config.DATA / "app.db")
    if getattr(local, "path", None) != path:
        local.db, local.path = sqlite3.connect(path, timeout=10, isolation_level=None), path
        local.db.row_factory = sqlite3.Row
        local.db.execute("PRAGMA foreign_keys = ON")
    return local.db


def setup():
    config.make_folders()
    db().execute("PRAGMA journal_mode = WAL")
    db().executescript(SCHEMA)
    db().execute("DELETE FROM sessions WHERE expires_at < ?", (now(),))
    # a live session cannot continue after a restart
    db().execute("UPDATE trips SET status = 'done' WHERE source = 'live' AND status = 'working'")
    for trip in rows("SELECT * FROM trips WHERE status = 'deleted'"):
        erase_trip(trip)


def one(sql, *args):
    return db().execute(sql, args).fetchone()


def rows(sql, *args):
    return db().execute(sql, args).fetchall()


def run(sql, *args):
    return db().execute(sql, args).lastrowid


# accounts

def add_user(email, password):
    """Return the new id, or None when the email is taken."""
    try:
        return run("INSERT INTO users (email, password, created_at, mail_kinds) VALUES (?, ?, ?, ?)",
                   email, hasher.hash(password), now(), " ".join(k for k, rule in RULES.items() if rule.email))
    except sqlite3.IntegrityError:
        return None


def check_user(email, password):
    user = one("SELECT * FROM users WHERE email = ?", email)
    try:
        hasher.verify(user["password"] if user else NOBODY, password)
    except VerificationError:
        return None
    return user


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def sign_in(user_id):
    token = secrets.token_urlsafe(32)
    run("INSERT INTO sessions VALUES (?, ?, ?)", digest(token), user_id,
        (datetime.now() + timedelta(days=SIGN_IN_DAYS)).isoformat(timespec="seconds"))
    return token


def signed_in(token):
    return token and one("SELECT users.* FROM sessions JOIN users ON users.id = user_id "
                         "WHERE token = ? AND expires_at > ?", digest(token), now())


def sign_out(token):
    run("DELETE FROM sessions WHERE token = ?", digest(token))


# trips and alerts

def add_trip(user_id, name, source, file=None):
    return run("INSERT INTO trips (user_id, name, source, status, file, created_at) VALUES (?, ?, ?, ?, ?, ?)",
               user_id, name, source, "queued" if source == "upload" else "working", file, now())


def set_trip(trip_id, **values):
    """Return False when the trip was deleted in the meantime."""
    names = ", ".join(f"{name} = ?" for name in values)
    return db().execute(f"UPDATE trips SET {names} WHERE id = ? AND status != 'deleted'",
                        (*values.values(), trip_id)).rowcount > 0


def get_trip(trip_id, user_id):
    return one("SELECT * FROM trips WHERE id = ? AND user_id = ? AND status != 'deleted'", trip_id, user_id)


def user_trips(user_id, limit=100):
    return rows("SELECT trips.*, (SELECT COUNT(*) FROM alerts WHERE trip_id = trips.id) AS found FROM trips "
                "WHERE user_id = ? AND status != 'deleted' ORDER BY id DESC LIMIT ?", user_id, limit)


def delete_trip(trip):
    """A trip that is being watched is only marked: whoever watches it erases it."""
    if not db().execute("UPDATE trips SET status = 'deleted' WHERE id = ? AND status = 'working'", (trip["id"],)).rowcount:
        erase_trip(trip)


def erase_trip(trip):
    for alert in rows("SELECT id FROM alerts WHERE trip_id = ?", trip["id"]):
        (config.SHOTS / f"{alert['id']}.jpg").unlink(missing_ok=True)
    (config.TRACKS / f"{trip['id']}.json").unlink(missing_ok=True)
    if trip["file"]:  # the upload and the copy made for the browser
        for path in config.VIDEOS.glob(trip["file"].split(".")[0].removesuffix("_web") + "*"):
            path.unlink(missing_ok=True)
    for path in (config.DATA / "outbox").glob(f"{trip['id']}-*.eml"):  # kept emails hold its pictures
        path.unlink(missing_ok=True)
    run("DELETE FROM trips WHERE id = ?", trip["id"])


def erase_if_deleted(trip_id):
    trip = one("SELECT * FROM trips WHERE id = ? AND status = 'deleted'", trip_id)
    if trip:
        erase_trip(trip)


def add_alert(trip_id, alert):
    return run('INSERT INTO alerts (trip_id, kind, start, "end", confidence) VALUES (?, ?, ?, ?, ?)',
               trip_id, alert.kind, alert.start, alert.end, alert.confidence)


def close_alert(alert_id, alert):
    run('UPDATE alerts SET "end" = ?, confidence = ? WHERE id = ?', alert.end, alert.confidence, alert_id)


def alerts_of(trip_id):
    return rows("SELECT * FROM alerts WHERE trip_id = ? ORDER BY start", trip_id)


def user_alerts(user_id, kind=None, limit=200):
    return rows("SELECT alerts.*, trips.name, trips.source, trips.created_at FROM alerts JOIN trips ON trips.id = trip_id "
                "WHERE user_id = ? AND trips.status != 'deleted' AND (? IS NULL OR kind = ?) ORDER BY trip_id DESC, start LIMIT ?",
                user_id, kind, kind, limit)


def totals(user_id):
    found = rows("SELECT kind, COUNT(*) n FROM alerts JOIN trips ON trips.id = trip_id "
                 "WHERE user_id = ? AND trips.status != 'deleted' GROUP BY kind", user_id)
    return {kind: 0 for kind in RULES} | {r["kind"]: r["n"] for r in found}
