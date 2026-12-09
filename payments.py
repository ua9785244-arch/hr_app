"""Paymob payments (Egypt, EGP): Intention API + Unified Checkout. Standard library only.

Flow
1. User clicks Upgrade  -> create_checkout() stores a pending order and returns a Paymob URL.
2. User pays on Paymob's hosted page (card / wallet / Fawry, depending on your integrations).
3. Paymob POSTs a signed callback to webhook_server.py -> handle_callback() verifies the
   HMAC, the amount and the currency, then auth.fulfil_order() activates the plan.
The browser redirect is NEVER trusted to activate anything.

Environment variables (see .env.example):
  PAYMOB_SECRET_KEY, PAYMOB_PUBLIC_KEY, PAYMOB_HMAC_SECRET,
  PAYMOB_INTEGRATION_IDS (comma-separated, e.g. card integration id),
  PUBLIC_WEBHOOK_URL  (https://your-domain/paymob/webhook),
  APP_URL             (https://your-app-domain, where users return after paying)
"""
import hashlib
import hmac
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request

import auth

logger = logging.getLogger(__name__)
BASE_URL = os.environ.get("PAYMOB_BASE_URL", "https://accept.paymob.com").rstrip("/")

# Order is fixed by Paymob (keys sorted alphabetically); booleans are lower-case text.
HMAC_FIELDS = (
    "amount_cents", "created_at", "currency", "error_occured", "has_parent_transaction",
    "id", "integration_id", "is_3d_secure", "is_auth", "is_capture", "is_refunded",
    "is_standalone_payment", "is_voided", "order.id", "owner", "pending",
    "source_data.pan", "source_data.sub_type", "source_data.type", "success",
)
PHONE_RE = re.compile(r"^\+?\d{10,15}$")


class PaymentError(Exception):
    """Message is safe to show to the user."""


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def is_configured() -> bool:
    return all(_env(k) for k in ("PAYMOB_SECRET_KEY", "PAYMOB_PUBLIC_KEY", "PAYMOB_HMAC_SECRET",
                                 "PAYMOB_INTEGRATION_IDS", "PUBLIC_WEBHOOK_URL", "APP_URL"))


def _integration_ids() -> list:
    try:
        return [int(x) for x in _env("PAYMOB_INTEGRATION_IDS").split(",") if x.strip()]
    except ValueError:
        raise PaymentError("Payment is not configured correctly.")


def create_checkout(user: dict, plan_key: str, phone: str) -> str:
    """Create a pending order and return the Paymob checkout URL."""
    if not is_configured():
        raise PaymentError("Online payment is not available right now.")
    phone = re.sub(r"[\s-]", "", phone or "")
    if not PHONE_RE.match(phone):
        raise PaymentError("Please enter a valid phone number (digits only, e.g. 01012345678).")
    try:
        order = auth.create_order(user["id"], plan_key)
    except ValueError as exc:
        raise PaymentError(str(exc))
    plan = auth.PLANS[plan_key]
    first, _, last = user["name"].partition(" ")
    body = {
        "amount": order["amount_cents"],
        "currency": auth.CURRENCY,
        "payment_methods": _integration_ids(),
        "items": [{"name": f"{plan['label']} plan (30 days)", "amount": order["amount_cents"],
                   "description": f"{plan['label']} subscription", "quantity": 1}],
        "billing_data": {"first_name": first or "NA", "last_name": last or "NA",
                         "email": user["email"], "phone_number": phone,
                         "apartment": "NA", "floor": "NA", "street": "NA", "building": "NA",
                         "city": "NA", "country": "EG", "state": "NA"},
        "special_reference": order["ref"],
        "extras": {"order_ref": order["ref"]},
        "notification_url": _env("PUBLIC_WEBHOOK_URL"),
        "redirection_url": _env("APP_URL").rstrip("/") + "/?" + urllib.parse.urlencode(
            {"order": order["ref"]}),
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/intention/", data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Token {_env('PAYMOB_SECRET_KEY')}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        logger.error("Paymob intention failed %s: %s", exc.code, exc.read()[:500])
        raise PaymentError("The payment provider rejected the request. Please try again later.")
    except (urllib.error.URLError, TimeoutError, ValueError):
        logger.exception("Paymob intention unreachable")
        raise PaymentError("Could not reach the payment provider. Please try again.")
    secret = data.get("client_secret")
    if not secret:
        logger.error("Paymob intention had no client_secret: %s", str(data)[:500])
        raise PaymentError("The payment provider returned an unexpected answer.")
    return f"{BASE_URL}/unifiedcheckout/?" + urllib.parse.urlencode(
        {"publicKey": _env("PAYMOB_PUBLIC_KEY"), "clientSecret": secret})


# ------------------------------------------------------------------ webhook side
def _dig(obj: dict, path: str):
    for part in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)
    return obj


def _text(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


def verify_hmac(obj: dict, received: str) -> bool:
    secret = _env("PAYMOB_HMAC_SECRET").encode()
    if not secret or not received:
        return False
    message = "".join(_text(_dig(obj, f)) for f in HMAC_FIELDS)
    expected = hmac.new(secret, message.encode(), hashlib.sha512).hexdigest()
    return hmac.compare_digest(expected, received.strip().lower())


def _order_ref(obj: dict) -> str | None:
    ref = _dig(obj, "order.merchant_order_id")
    if not ref:  # fallback: the extras we sent with the intention
        claims = obj.get("payment_key_claims") or {}
        extra = claims.get("extra") or (claims.get("extras") or {})
        ref = _dig(extra, "creation_extras.order_ref") or extra.get("order_ref")
    return str(ref) if ref else None


def handle_callback(payload: dict, received_hmac: str) -> tuple:
    """Process a 'transaction processed' callback. Returns (http_status, message)."""
    obj = payload.get("obj") if isinstance(payload, dict) else None
    if not isinstance(obj, dict) or payload.get("type") != "TRANSACTION":
        return 200, "ignored"
    if not verify_hmac(obj, received_hmac):
        auth.log_system("webhook_bad_hmac", str(obj.get("id")))
        return 403, "bad signature"
    ref, txn_id = _order_ref(obj), str(obj.get("id"))
    if obj.get("is_refunded") or obj.get("is_voided"):
        auth.log_system("payment_refund_or_void", f"txn={txn_id} ref={ref}")  # review manually
        return 200, "refund noted"
    if not obj.get("success") or obj.get("pending"):
        return 200, "not successful"
    if not ref:
        auth.log_system("webhook_no_order", f"txn={txn_id}")
        return 200, "no order reference"
    result = auth.fulfil_order(ref, txn_id, int(obj.get("amount_cents") or 0),
                               str(obj.get("currency") or ""))
    if result in ("unknown_order", "mismatch"):
        auth.log_system("webhook_" + result, f"txn={txn_id} ref={ref}")
    return 200, result
