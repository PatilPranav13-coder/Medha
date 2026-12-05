"""Private data-factory intake. The current message and consent are the source of truth."""
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import ChatPoolCandidate, Conversation, Message, User

CONSENT_VERSION = "personal-chat-v1"


def queue_if_consented(db: Session, user_id: str, message_id: str) -> None:
    # Serialize new contributions with withdrawal. The caller has already flushed
    # its message, which also acquires the SQLite writer lock.
    opted_in = db.scalar(select(User.share_new_messages).where(User.id == user_id).with_for_update())
    if opted_in:
        db.add(ChatPoolCandidate(message_id=message_id, consent_version=CONSENT_VERSION))


def withdraw(db: Session, user_id: str) -> None:
    owned_messages = select(Message.id).join(Conversation).where(Conversation.user_id == user_id)
    db.execute(delete(ChatPoolCandidate).where(ChatPoolCandidate.message_id.in_(owned_messages)))


def pending():
    return (select(ChatPoolCandidate.message_id, ChatPoolCandidate.consent_version,
                   ChatPoolCandidate.contributed_at, Message.content)
            .join(Message, Message.id == ChatPoolCandidate.message_id)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .join(User, User.id == Conversation.user_id)
            .where(User.share_new_messages.is_(True), Conversation.project_id.is_(None),
                   Message.role == "user", ChatPoolCandidate.consent_version == CONSENT_VERSION))
