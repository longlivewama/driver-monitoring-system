"""The home page, uploads, and the page of one trip."""
import json
import uuid
from pathlib import Path
from urllib.parse import unquote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from ... import config
from ...services import store
from ...vision.rules import RULES
from ..common import engine, own_trip, page, signed_in

router = APIRouter()


@router.get("/")
def home(request: Request, user=Depends(signed_in)):
    return page(request, "home.html", user=user, trips=store.user_trips(user["id"]), totals=store.totals(user["id"]),
                types=",".join(sorted(config.VIDEO_TYPES)))


@router.post("/upload")
async def upload(request: Request, user=Depends(signed_in)):
    """The file is the whole request body, so it goes straight to the disk."""
    name = "".join(c for c in unquote(request.headers.get("x-file-name", "")) if c.isprintable())[:120] or "Video"
    ending = Path(name).suffix.lower()
    if ending not in config.VIDEO_TYPES:
        raise HTTPException(415, "Choose a video file: " + ", ".join(sorted(t[1:] for t in config.VIDEO_TYPES)) + ".")
    path, size = config.VIDEOS / (uuid.uuid4().hex + ending), 0
    try:
        with open(path, "wb") as file:
            async for part in request.stream():
                size += len(part)
                if size > config.MAX_UPLOAD:
                    raise HTTPException(413, "The video is larger than 1 GB. Cut it into parts.")
                await run_in_threadpool(file.write, part)
        if not size:
            raise HTTPException(400, "The file is empty.")
    except BaseException:  # also when the browser goes away
        path.unlink(missing_ok=True)
        raise
    trip_id = store.add_trip(user["id"], name, "upload", path.name)
    engine.jobs.put(trip_id)
    return {"trip": trip_id}


@router.get("/trips/{trip_id}")
def trip_page(request: Request, trip=Depends(own_trip), user=Depends(signed_in)):
    alerts = store.alerts_of(trip["id"])
    return page(request, "trip.html", user=user, trip=trip, alerts=alerts, kinds=[k for k in RULES if any(a["kind"] == k for a in alerts)])


@router.get("/trips/{trip_id}/status")
def trip_status(trip=Depends(own_trip)):
    waiting = store.one("SELECT COUNT(*) n FROM trips WHERE status IN ('queued', 'working') AND source = 'upload' AND id < ?", trip["id"])
    return {"status": trip["status"], "progress": trip["progress"], "waiting": waiting["n"]}


@router.get("/trips/{trip_id}/video")
def trip_video(trip=Depends(own_trip)):
    if not trip["file"] or not (config.VIDEOS / trip["file"]).exists():
        raise HTTPException(404, "There is no video for this trip.")
    return FileResponse(config.VIDEOS / trip["file"])


@router.get("/trips/{trip_id}/track")
def trip_track(trip=Depends(own_trip)):
    path = config.TRACKS / f"{trip['id']}.json"
    return JSONResponse(json.loads(path.read_text()) if path.exists() else [])


@router.post("/trips/{trip_id}/delete")
def trip_delete(trip=Depends(own_trip)):
    store.delete_trip(trip)
    return RedirectResponse("/", 303)
