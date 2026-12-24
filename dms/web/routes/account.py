"""Create an account, sign in, sign out."""
import time

from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

from ...services import store
from ..common import COOKIE, page

router = APIRouter()
TRIES, TRY_SECONDS = 5, 300  # wrong passwords allowed per email in this time
wrong = {}  # email -> times of wrong passwords


@router.get("/login")
def login_page(request: Request):
    return page(request, "account.html", new=False)


@router.get("/signup")
def signup_page(request: Request):
    return page(request, "account.html", new=True)


def enter(user_id):
    answer = RedirectResponse("/", 303)
    answer.set_cookie(COOKIE, store.sign_in(user_id), max_age=store.SIGN_IN_DAYS * 86400, httponly=True, samesite="lax")
    return answer


@router.post("/login")
def login(request: Request, email: str = Form(""), password: str = Form("")):
    email, now = email.strip().lower(), time.monotonic()
    for old in [e for e, times in wrong.items() if now - times[-1] > TRY_SECONDS]:
        del wrong[old]
    recent = [t for t in wrong.get(email, []) if now - t < TRY_SECONDS]
    if len(recent) >= TRIES:
        return page(request, "account.html", 429, new=False, email=email,
                    error="Too many wrong passwords. Wait 5 minutes and try again.")
    user = store.check_user(email, password[:200])
    if not user:
        wrong[email] = recent + [now]
        return page(request, "account.html", 401, new=False, email=email, error="The email or the password is wrong.")
    wrong.pop(email, None)
    return enter(user["id"])


@router.post("/signup")
def signup(request: Request, email: str = Form(""), password: str = Form("")):
    email = email.strip().lower()
    name, _, host = email.partition("@")
    error = None
    if not name or "." not in host or "@" in host or len(email) > 254 or any(c.isspace() for c in email):
        error = "Type a full email address, like name@example.com."
    elif not 8 <= len(password) <= 200:
        error = "The password needs at least 8 characters." if len(password) < 8 else "The password is too long."
    user_id = None if error else store.add_user(email, password)
    if not user_id:
        return page(request, "account.html", 400, new=True, email=email,
                    error=error or "This email already has an account. Sign in instead.")
    return enter(user_id)


@router.post("/logout")
def logout(request: Request):
    store.sign_out(request.cookies.get(COOKIE, ""))
    answer = RedirectResponse("/login", 303)
    answer.delete_cookie(COOKIE)
    return answer
