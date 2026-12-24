"""The log of all alerts, and their pictures."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from ... import config
from ...services import store
from ...vision.rules import RULES
from ..common import page, signed_in

router = APIRouter()


@router.get("/alerts")
def alerts_page(request: Request, kind: str = "", user=Depends(signed_in)):
    kind = kind if kind in RULES else None
    return page(request, "alerts.html", user=user, kind=kind, totals=store.totals(user["id"]),
                alerts=store.user_alerts(user["id"], kind))


@router.get("/shots/{alert_id}.jpg")
def shot(alert_id: int, user=Depends(signed_in)):
    path = config.SHOTS / f"{alert_id}.jpg"
    mine = store.one("SELECT 1 FROM alerts JOIN trips ON trips.id = trip_id WHERE alerts.id = ? AND user_id = ?", alert_id, user["id"])
    if not mine or not path.exists():
        raise HTTPException(404, "There is no picture for this alert.")
    return FileResponse(path)
