"""Puts the site together: start and stop, protection, and the routes."""
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..services import store
from .common import HERE, NotSignedIn, engine, lives
from .routes import account, alerts, live, settings, trips


@asynccontextmanager
async def lifespan(_):
    store.setup()
    engine.start()
    yield
    for trip_id in list(lives.open):
        lives.stop(trip_id)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
for part in (account, trips, alerts, live, settings):
    app.include_router(part.router)


@app.middleware("http")
async def guard(request, call_next):
    """Refuse changes asked for by other websites, and only load our own scripts and styles."""
    origin = request.headers.get("origin")
    if request.method != "GET" and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return Response("This request came from another website.", status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
        "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    static = request.url.path.startswith("/static")  # checked for a newer version each time
    response.headers["Cache-Control"] = "no-cache" if static else "private, no-store"
    return response


# added last, so it runs first: other host names cannot be pointed at this computer
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.exception_handler(NotSignedIn)
def ask_to_sign_in(request, _):
    if "text/html" in request.headers.get("accept", ""):
        return RedirectResponse("/login", 303)
    return JSONResponse({"detail": "Your sign-in has ended. Sign in again."}, 401)
