"""The live camera: the browser sends one picture at a time."""
import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ... import config
from ..common import lives, page, signed_in

router = APIRouter()
MAX_PICTURE = 4 * 1024 ** 2


@router.get("/live")
def live_page(request: Request, user=Depends(signed_in)):
    return page(request, "live.html", user=user, fps=config.FPS)


@router.post("/live/start")
def live_start(user=Depends(signed_in)):
    return {"trip": lives.start(user["id"])}


@router.post("/live/{trip_id}/frame")
async def live_frame(trip_id: int, request: Request, user=Depends(signed_in)):
    live = lives.get(trip_id, user["id"])
    if not live:
        raise HTTPException(410, "This live session is over. Start a new one.")
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_PICTURE:
            raise HTTPException(413, "The picture is too large.")

    def look():
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if frame is None:
            raise HTTPException(400, "This is not a picture.")
        return live.add(frame)

    state = await run_in_threadpool(look)
    if state is None:
        raise HTTPException(410, "This live session is over. Start a new one.")
    return state


@router.post("/live/{trip_id}/stop")
def live_stop(trip_id: int, user=Depends(signed_in)):
    if lives.get(trip_id, user["id"]):
        lives.stop(trip_id)
    return {"trip": trip_id}
