"""Self-service subscriptions backed by the deployment's Stripe account."""
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.db import get_db
from app.models import User

router = APIRouter(prefix="/api/account/subscription", tags=["account"])


def configured() -> bool:
    origin = urlsplit(settings.billing_origin)
    secure = origin.scheme == "https" or (
        origin.scheme == "http" and origin.hostname in {"localhost", "127.0.0.1", "::1"})
    return bool(settings.stripe_secret and settings.stripe_price and secure
                and settings.billing_origin in settings.cors_origins)


def stripe(method: str, path: str, fields: dict | None = None, key: str = "") -> dict:
    headers = {"Authorization": f"Bearer {settings.stripe_secret}"}
    if key:
        headers["Idempotency-Key"] = key
    try:
        response = httpx.request(method, f"https://api.stripe.com/v1/{path}", headers=headers,
                                 params=fields if method == "GET" else None,
                                 data=fields if method == "POST" else None, timeout=10)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "Billing is temporarily unavailable. Try again shortly.") from exc


def subscription(customer_id: str) -> dict | None:
    # Query the provider on each visit, including the return from hosted checkout.
    # The browser never supplies customer IDs, prices or entitlement state.
    result = stripe("GET", "subscriptions", {"customer": customer_id, "limit": 100})
    current = [entry for entry in result["data"] if entry.get("metadata", {}).get("medha_plan") == "supporter"
               and entry["status"] not in {"canceled", "incomplete_expired"}]
    return next((entry for entry in current if entry["status"] in {"active", "trialing"}), next(iter(current), None))


@router.get("")
def status(user: User = Depends(get_current_user)):
    enabled = configured()
    if not enabled and user.billing_customer_id:
        raise HTTPException(503, "Billing is unavailable on this deployment.")
    sub = subscription(user.billing_customer_id) if user.billing_customer_id else None
    active = sub and sub["status"] in {"active", "trialing"}
    return {"plan": "supporter" if active else "free", "status": sub["status"] if sub else "free",
            "cancel_at_period_end": bool(sub and (sub.get("cancel_at_period_end") or sub.get("cancel_at"))),
            "checkout_available": enabled and sub is None, "portal_available": enabled and bool(user.billing_customer_id)}


def hosted_link(data: dict, host: str) -> dict:
    url = data.get("url", "")
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc != host:
        raise HTTPException(502, "The billing provider did not return a hosted session.")
    return {"url": url}


@router.post("/checkout")
def checkout(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not configured():
        raise HTTPException(503, "Subscriptions are not configured on this deployment.")
    user = db.scalars(select(User).where(User.id == user.id).with_for_update()
                      .execution_options(populate_existing=True)).one()
    if not user.billing_customer_id:
        customer = stripe("POST", "customers", {"email": user.email, "metadata[medha_user_id]": user.id},
                          key=f"medha-customer-{user.id}")
        user.billing_customer_id = customer["id"]
    if subscription(user.billing_customer_id):
        raise HTTPException(409, "Use Manage billing for your existing subscription.")
    if user.billing_checkout_id:
        previous = stripe("GET", f"checkout/sessions/{user.billing_checkout_id}")
        if previous["status"] == "open":
            return hosted_link(previous, "checkout.stripe.com")
    return_url = settings.billing_origin + "/settings#subscription"
    session = stripe("POST", "checkout/sessions", {
        "mode": "subscription", "customer": user.billing_customer_id, "line_items[0][price]": settings.stripe_price,
        "subscription_data[metadata][medha_plan]": "supporter", "line_items[0][quantity]": "1", "success_url": return_url, "cancel_url": return_url,
    }, key=f"medha-checkout-{user.id}-{user.billing_checkout_id or 'first'}")
    result = hosted_link(session, "checkout.stripe.com")
    user.billing_checkout_id = session["id"]
    db.commit()
    return result


@router.post("/portal")
def portal(user: User = Depends(get_current_user)):
    if not configured():
        raise HTTPException(503, "Subscriptions are not configured on this deployment.")
    if not user.billing_customer_id:
        raise HTTPException(409, "This account has no billing customer.")
    session = stripe("POST", "billing_portal/sessions", {"customer": user.billing_customer_id,
                     "return_url": settings.billing_origin + "/settings#subscription"})
    return hosted_link(session, "billing.stripe.com")
