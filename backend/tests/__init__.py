"""Medha backend tests."""


def signup_details(email: str, password: str) -> dict:
    from app.api.auth import NOTICE_VERSION

    return {"email": email, "password": password, "consent": True, "consent_version": NOTICE_VERSION}
