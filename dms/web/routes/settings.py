"""Email settings."""
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse, Response

from ...services import mailer, store
from ...vision.rules import RULES
from ..common import page, signed_in

router = APIRouter()


@router.get("/settings")
def settings_page(request: Request, user=Depends(signed_in), saved: bool = False):
    return page(request, "settings.html", user=user, chosen=user["mail_kinds"].split(), server=mailer.server(), saved=saved,
                mails=store.rows("SELECT * FROM mails WHERE user_id = ? ORDER BY id DESC LIMIT 10", user["id"]))


@router.post("/settings")
def settings_save(mail_on: bool = Form(False), kinds: list[str] = Form([]), user=Depends(signed_in)):
    store.run("UPDATE users SET mail_on = ?, mail_kinds = ? WHERE id = ?",
              int(mail_on), " ".join(k for k in RULES if k in kinds), user["id"])
    return RedirectResponse("/settings?saved=1", 303)


@router.post("/settings/test-email")
def settings_test(user=Depends(signed_in)):
    error = mailer.send_and_log(user, "Test from Driver Monitoring", "Email alerts work.\n")
    good = (f"Sent to {user['email']}. Check your inbox and the spam folder." if mailer.server()
            else "No mail server is set, so it was kept here. Open it in the list below.")
    return {"ok": not error, "message": error or good}


def own_mail(mail_id: int, user=Depends(signed_in)):
    mail = store.one("SELECT * FROM mails WHERE id = ? AND user_id = ?", mail_id, user["id"])
    if not mail:
        raise HTTPException(404, "There is no such email.")
    return mail


@router.get("/settings/mails/{mail_id}")
def mail_page(request: Request, mail=Depends(own_mail), user=Depends(signed_in)):
    copy = mailer.copy_of(mail["id"])
    text = copy.get_body(("plain",)).get_content() if copy else None
    return page(request, "mail.html", user=user, mail=mail, copy=copy, text=text,
                picture=bool(copy and any(copy.iter_attachments())))


@router.get("/settings/mails/{mail_id}/picture")
def mail_picture(mail=Depends(own_mail)):
    copy = mailer.copy_of(mail["id"])
    part = next(copy.iter_attachments(), None) if copy else None
    if part is None:
        raise HTTPException(404, "This email has no picture.")
    return Response(part.get_content(), media_type="image/jpeg")
