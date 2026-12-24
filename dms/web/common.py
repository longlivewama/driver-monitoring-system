"""What every part of the site shares: templates, who is signed in, the running engine."""
from pathlib import Path

from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates

from ..pipeline.engine import Engine
from ..pipeline.live import LiveSessions
from ..services import mailer, store
from ..vision.rules import RULES

HERE = Path(__file__).resolve().parent
COOKIE = "dms_session"

engine = Engine()
lives = LiveSessions(engine)

pages = Jinja2Templates(directory=HERE / "templates")
pages.env.globals["RULES"] = RULES
pages.env.filters["clock"] = mailer.clock
pages.env.filters["when"] = lambda text: text.replace("T", " ")[:16]


class NotSignedIn(Exception):
    pass


def signed_in(request: Request):
    user = store.signed_in(request.cookies.get(COOKIE))
    if not user:
        raise NotSignedIn
    return user


def own_trip(trip_id: int, user=Depends(signed_in)):
    trip = store.get_trip(trip_id, user["id"])
    if not trip:
        raise HTTPException(404, "This trip does not exist.")
    return trip


def page(request, name, status=200, **values):
    return pages.TemplateResponse(request, name, values, status_code=status)
