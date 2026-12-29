"""Private, session-scoped account settings and portable chat history."""
import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db import SessionLocal, get_db
from app.models import AccountSession, Conversation, Message, User
from app.schemas import ConversationView, MessageView
from app.services.chat_pool import pending, withdraw
from app.services.conversation_summary import summary_view
from app.services.message_attachments import attachment_receipts

router = APIRouter(prefix="/api/account", tags=["account"])


class ProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    display_name: str = Field(max_length=80)
    response_preferences: str = Field(max_length=2000)


class ContributionChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


@router.get("")
def account(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    counts = db.execute(select(func.count(func.distinct(Conversation.id)), func.count(Message.id))
                        .select_from(Conversation).outerjoin(Message)
                        .where(Conversation.user_id == user.id)).one()
    candidates = db.scalar(select(func.count()).select_from(pending().where(User.id == user.id).subquery()))
    return {"email": user.email, "display_name": user.display_name, "response_preferences": user.response_preferences,
            "share_new_messages": user.share_new_messages, "pending_messages": candidates,
            "conversations": counts[0], "messages": counts[1]}


@router.patch("/profile")
def save_profile(body: ProfileInput, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user.display_name = body.display_name
    user.response_preferences = body.response_preferences
    db.commit()
    return body


@router.patch("/contributions")
def set_contributions(body: ContributionChoice, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.execute(update(User).where(User.id == user.id).values(share_new_messages=body.enabled))
    if not body.enabled:
        withdraw(db, user.id)
    db.commit()
    return {"enabled": body.enabled}


def chat_records(user_id: str) -> Iterator[str]:
    with SessionLocal() as db:
        # Headers and messages use one ordered cursor. Recheck summary and
        # attachment permissions separately at the start of each conversation.
        rows = (select(Conversation, Message).outerjoin(Message).where(Conversation.user_id == user_id)
                .order_by(Conversation.id, Message.created_at, Message.id).execution_options(yield_per=100))
        last_id = None
        for thread, message in db.execute(rows):
            if thread.id != last_id:
                record = ConversationView.model_validate(thread).model_dump(mode="json")
                context = summary_view(db, thread.id, user_id)
                if context["summary"]:
                    context["summary"]["updated_at"] = context["summary"]["updated_at"].isoformat()
                context["attachments"] = attachment_receipts(db, thread, user_id)
                yield json.dumps({"type": "conversation", **record, "context": context}, ensure_ascii=False) + "\n"
                last_id = thread.id
            if message is not None:
                record = MessageView.model_validate(message).model_dump(mode="json")
                yield json.dumps({"type": "message", "conversation_id": thread.id, **record},
                                 ensure_ascii=False) + "\n"


@router.get("/chats/export")
def export(user: User = Depends(get_current_user)):
    return StreamingResponse(chat_records(user.id), media_type="application/x-ndjson",
                             headers={"Content-Disposition": 'attachment; filename="medha-chats.jsonl"'})


@router.delete("/sessions", status_code=204)
def sign_out_everywhere(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.execute(delete(AccountSession).where(AccountSession.user_id == user.id))
    db.commit()
    response = Response(status_code=204)
    response.delete_cookie("medha_session", path="/")
    return response
