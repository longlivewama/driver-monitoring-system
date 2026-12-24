"""Where things are kept, and the settings from the .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_env(path):
    if path.exists():
        for line in path.read_text().splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and not name.startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


read_env(ROOT / ".env")
DATA = Path(os.environ.get("DMS_DATA", ROOT / "data"))
VIDEOS, SHOTS, TRACKS = DATA / "videos", DATA / "shots", DATA / "tracks"
FPS = 5  # frames looked at per second
MAX_UPLOAD = 1024 ** 3  # 1 GB
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
LIVE_IDLE = 20  # seconds without a picture before a live session is closed
MAIL_PAUSE = 300  # live camera: at most one email per behaviour in this many seconds


def make_folders():
    for folder in (VIDEOS, SHOTS, TRACKS):
        folder.mkdir(parents=True, exist_ok=True)
    DATA.chmod(0o700)  # faces and accounts: only this user of the computer
