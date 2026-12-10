"""Accounts, login and subscription plans (SQLite + standard library only).

- Passwords are stored as salted PBKDF2-SHA256 hashes, never in plain text.
- A "file" is counted once per distinct CSV content per user, so re-opening
  the same file does not use up quota.
- Accounts have a first and a last name. When SMTP is configured, an account must
  confirm its email with a 6-digit code, and a forgotten password is reset with
  an emailed code. Codes are stored hashed, expire, and allow few attempts.
- Online payment (payments.py) is a FUTURE feature and is switched off in the
  interface. Plans are granted by an admin with `set_plan`. If payment is switched
  on later, a plan is activated ONLY by `fulfil_order`, which the verified webhook calls.
"""
import hashlib
import hmac
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

DB_PATH = Path(__file__).with_name("users.db")
CURRENCY = "EGP"
# Admins are set outside the code:  ADMIN_EMAILS="you@mail.com,partner@mail.com"
# An admin must also have a VERIFIED email (see is_admin).
ADMIN_EMAILS = {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}
PBKDF2_ROUNDS = 200_000
MIN_PASSWORD = 8
MAX_ATTEMPTS = 5
LOCK_MINUTES = 10
PLAN_DAYS = 30
CODE_MINUTES = 15        # how long an emailed code stays valid
CODE_MAX_ATTEMPTS = 5    # wrong guesses allowed for one code
RESEND_SECONDS = 60      # shortest time between two emails to the same person
SMTP_TIMEOUT = 15
SUPPORT_MAX_PER_HOUR = 3     # support messages one person may send in an hour
SUPPORT_MIN_MESSAGE = 10
SUPPORT_MAX_MESSAGE = 2000

# limit=None means unlimited. Free is a lifetime allowance; paid plans reset
# with every 30-day billing period.
PLANS = {
    "free": {"label": "Free", "price": 0, "limit": 3, "icon": "🆓",
             "perks": ["3 customer files in total", "All features included"]},
    "starter": {"label": "Starter", "price": 299, "limit": 20, "icon": "🚀",
                "perks": ["20 files / month", "All features included"]},
    "pro": {"label": "Pro", "price": 799, "limit": 100, "icon": "⭐",
            "perks": ["100 files / month", "All features included"]},
    "business": {"label": "Business", "price": 1999, "limit": None, "icon": "🏢",
                 "perks": ["Unlimited files", "All features included"]},
}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Letters of any language, with single spaces, hyphens or apostrophes between parts.
NAME_RE = re.compile(r"[^\W\d_]+(?:[ '\u2019\-][^\W\d_]+)*")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _connect() -> sqlite3.Connection:
    # The Streamlit app and the webhook server are separate processes sharing
    # this file, so wait for locks and use WAL for safe concurrent access.
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                first_name TEXT NOT NULL DEFAULT '',
                last_name TEXT NOT NULL DEFAULT '',
                email TEXT NOT NULL UNIQUE,
                email_verified INTEGER NOT NULL DEFAULT 0,
                salt TEXT NOT NULL,
                pw_hash TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free',
                plan_started TEXT,
                plan_expires TEXT,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                file_hash TEXT NOT NULL,
                file_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS payments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                plan TEXT NOT NULL,
                amount REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ref TEXT NOT NULL UNIQUE,
                user_id INTEGER NOT NULL REFERENCES users(id),
                plan TEXT NOT NULL,
                amount_cents INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                gateway_txn_id TEXT UNIQUE,
                created_at TEXT NOT NULL,
                paid_at TEXT
            );
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action TEXT NOT NULL,
                detail TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS email_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                purpose TEXT NOT NULL,
                salt TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_usage_user ON usage(user_id, file_hash);
        """)
        _migrate(conn)


def _migrate(conn) -> None:
    """Upgrade a database made by an older version (adds the new user columns)."""
    have = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
    if "first_name" not in have:
        conn.execute("ALTER TABLE users ADD COLUMN first_name TEXT NOT NULL DEFAULT ''")
        conn.execute("UPDATE users SET first_name = name")
    if "last_name" not in have:
        conn.execute("ALTER TABLE users ADD COLUMN last_name TEXT NOT NULL DEFAULT ''")
    if "email_verified" not in have:
        conn.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0")
        conn.execute("UPDATE users SET email_verified = 1")  # accounts that already existed


def _log(conn, user_id, action: str, detail: str = "") -> None:
    conn.execute("INSERT INTO activity (user_id, action, detail, created_at) VALUES (?,?,?,?)",
                 (user_id, action, detail[:200], _now().isoformat()))


def log_event(user_id, action: str, detail: str = "") -> None:
    with closing(_connect()) as conn, conn:
        _log(conn, user_id, action, detail)


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS).hex()


def email_configured() -> bool:
    return bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_USER")
                and os.environ.get("SMTP_PASSWORD"))


def send_email(to: str, subject: str, body: str, reply_to: str | None = None) -> bool:
    """Sends one plain-text email through the SMTP server named in the environment."""
    if not email_configured():
        return False
    message = EmailMessage()
    message["From"] = os.environ.get("MAIL_FROM") or os.environ["SMTP_USER"]
    message["To"], message["Subject"] = to, subject
    if reply_to:
        message["Reply-To"] = reply_to
    message.set_content(body)
    host = os.environ["SMTP_HOST"]
    try:
        port = int(os.environ.get("SMTP_PORT", "587"))
        context = ssl.create_default_context()
        if port == 465:
            server = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT, context=context)
        else:
            server = smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT)
        with server:
            if port != 465:
                server.starttls(context=context)
            server.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
            server.send_message(message)
    except (OSError, ValueError, smtplib.SMTPException) as exc:
        log_system("email_failed", type(exc).__name__)
        return False
    return True


def _code_hash(code: str, salt: str) -> str:
    return hashlib.sha256((salt + code).encode()).hexdigest()


def _issue_code(user_id: int, purpose: str, email: str) -> bool:
    """Stores a new 6-digit code (hashed) and emails it. Returns True when it was sent."""
    code, salt, now = f"{secrets.randbelow(1_000_000):06d}", secrets.token_hex(8), _now()
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM email_codes WHERE user_id = ? AND purpose = ?", (user_id, purpose))
        conn.execute(
            "INSERT INTO email_codes (user_id, purpose, salt, code_hash, expires_at, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (user_id, purpose, salt, _code_hash(code, salt),
             (now + timedelta(minutes=CODE_MINUTES)).isoformat(), now.isoformat()))
    what = "confirm your email address" if purpose == "verify" else "reset your password"
    sent = send_email(email, f"Your HR Attrition Pro code: {code}",
                      f"Use this code to {what}:\n\n    {code}\n\n"
                      f"It is valid for {CODE_MINUTES} minutes. If you did not ask for it, ignore this email.")
    log_event(user_id, "code_sent" if sent else "code_failed", purpose)
    return sent


def _check_code(conn, user_id: int, purpose: str, code: str) -> str:
    """Returns ok, wrong, expired or locked. A wrong guess is counted."""
    row = conn.execute("SELECT * FROM email_codes WHERE user_id = ? AND purpose = ?",
                       (user_id, purpose)).fetchone()
    if row is None or datetime.fromisoformat(row["expires_at"]) < _now():
        return "expired"
    if row["attempts"] >= CODE_MAX_ATTEMPTS:
        return "locked"
    if hmac.compare_digest(_code_hash(code.strip(), row["salt"]), row["code_hash"]):
        return "ok"
    conn.execute("UPDATE email_codes SET attempts = attempts + 1 WHERE id = ?", (row["id"],))
    return "wrong"


UNVERIFIED_MESSAGE = "Please confirm your email first. Use the Verify email tab."
CODE_PROBLEMS = {
    "wrong": "That code is not correct.",
    "expired": "That code has expired. Ask for a new one.",
    "locked": "Too many wrong codes. Ask for a new one.",
}


def register(first_name: str, last_name: str, email: str, password: str) -> tuple:
    """Returns (ok, message)."""
    first, last, email = first_name.strip(), last_name.strip(), email.strip().lower()
    for label, value in (("first name", first), ("last name", last)):
        if not 1 <= len(value) <= 30 or not NAME_RE.fullmatch(value):
            return False, f"Please enter a valid {label} (letters only, up to 30 characters)."
    if not EMAIL_RE.match(email) or len(email) > 120:
        return False, "Please enter a valid email address."
    if len(password) < MIN_PASSWORD:
        return False, f"Password must be at least {MIN_PASSWORD} characters."
    salt, needs_email = secrets.token_bytes(16), email_configured()
    try:
        with closing(_connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO users (name, first_name, last_name, email, email_verified, salt, pw_hash,"
                " created_at) VALUES (?,?,?,?,?,?,?,?)",
                (f"{first} {last}", first, last, email, 0 if needs_email else 1, salt.hex(),
                 _hash(password, salt), _now().isoformat()))
            new_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        return False, "This email is already registered. Try logging in."
    log_event(new_id, "register", email)
    if not needs_email:
        return True, "Account created! Email checks are not set up on this server, so you can log in now."
    if _issue_code(new_id, "verify", email):
        return True, f"Account created! We sent a 6-digit code to {email}. Enter it in the Verify email tab."
    return True, "Account created, but the email could not be sent. Use Resend code in the Verify email tab."


def verify_email(email: str, code: str) -> tuple:
    """Confirms the email address with the emailed code. Returns (ok, message)."""
    email = email.strip().lower()
    with closing(_connect()) as conn, conn:
        user = conn.execute("SELECT id, email_verified FROM users WHERE email = ?", (email,)).fetchone()
        if user is None:
            return False, CODE_PROBLEMS["wrong"]  # same answer, so accounts are not revealed
        if user["email_verified"]:
            return True, "Your email is already confirmed. You can log in."
        result = _check_code(conn, user["id"], "verify", code)
        if result != "ok":
            return False, CODE_PROBLEMS[result]
        conn.execute("UPDATE users SET email_verified = 1 WHERE id = ?", (user["id"],))
        conn.execute("DELETE FROM email_codes WHERE user_id = ?", (user["id"],))
        _log(conn, user["id"], "email_verified", email)
    return True, "Email confirmed! You can log in now."


def send_code(email: str, purpose: str) -> tuple:
    """Sends a verify or reset code. The answer never says whether the account exists."""
    email = email.strip().lower()
    generic = "If this email has an account, we have sent it a code."
    if not email_configured():
        return False, "Email is not set up on this server, so codes cannot be sent."
    with closing(_connect()) as conn:
        user = conn.execute("SELECT id, email_verified FROM users WHERE email = ?", (email,)).fetchone()
        recent = None if user is None else conn.execute(
            "SELECT created_at FROM email_codes WHERE user_id = ? AND purpose = ?",
            (user["id"], purpose)).fetchone()
    if user is None or (purpose == "verify" and user["email_verified"]):
        return True, generic
    if recent and datetime.fromisoformat(recent["created_at"]) > _now() - timedelta(seconds=RESEND_SECONDS):
        return False, f"Please wait {RESEND_SECONDS} seconds before asking for another code."
    if _issue_code(user["id"], purpose, email):
        return True, generic
    return False, "We could not send the email. Please try again later."


def reset_password(email: str, code: str, new_password: str) -> tuple:
    """Sets a new password with an emailed code. Returns (ok, message)."""
    email = email.strip().lower()
    if len(new_password) < MIN_PASSWORD:
        return False, f"Password must be at least {MIN_PASSWORD} characters."
    with closing(_connect()) as conn, conn:
        user = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if user is None:
            return False, CODE_PROBLEMS["wrong"]
        result = _check_code(conn, user["id"], "reset", code)
        if result != "ok":
            return False, CODE_PROBLEMS[result]
        salt = secrets.token_bytes(16)
        # A reset code proves control of the mailbox, so the email counts as confirmed too.
        conn.execute("UPDATE users SET salt = ?, pw_hash = ?, failed_attempts = 0, locked_until = NULL,"
                     " email_verified = 1 WHERE id = ?", (salt.hex(), _hash(new_password, salt), user["id"]))
        conn.execute("DELETE FROM email_codes WHERE user_id = ?", (user["id"],))
        _log(conn, user["id"], "password_reset", email)
    return True, "Password changed. You can log in with the new password."


def support_email() -> str:
    """The mailbox that receives support messages (environment variable SUPPORT_EMAIL)."""
    return os.environ.get("SUPPORT_EMAIL", "").strip()


def support_configured() -> bool:
    return bool(support_email()) and email_configured()


def send_support_message(user: dict | None, name: str, email: str, subject: str, message: str) -> tuple:
    """Emails a support request to SUPPORT_EMAIL. Returns (ok, message)."""
    if not support_configured():
        return False, "Support by email is not set up on this server yet."
    clean = lambda text: " ".join(text.split())  # noqa: E731  (no line breaks inside email headers)
    name, email, subject = clean(name)[:60], clean(email).lower(), clean(subject)[:100]
    message = message.strip()
    if not name:
        return False, "Please enter your name."
    if not EMAIL_RE.match(email) or len(email) > 120:
        return False, "Please enter a valid email address, so that we can reply."
    if len(subject) < 3:
        return False, "Please write a short subject (at least 3 characters)."
    if not SUPPORT_MIN_MESSAGE <= len(message) <= SUPPORT_MAX_MESSAGE:
        return False, (f"Please write a message of {SUPPORT_MIN_MESSAGE} to "
                       f"{SUPPORT_MAX_MESSAGE} characters.")
    since = (_now() - timedelta(hours=1)).isoformat()
    with closing(_connect()) as conn:
        recent = conn.execute("SELECT COUNT(*) FROM activity WHERE action = 'support_sent'"
                              " AND detail = ? AND created_at > ?", (email, since)).fetchone()[0]
    if recent >= SUPPORT_MAX_PER_HOUR:
        return False, "You have sent several messages already. Please wait a while before writing again."
    who = f"user #{user['id']}, plan {user['plan']}" if user else "not logged in"
    body = f"From: {name} <{email}> ({who})\n\n{message}\n"
    if not send_email(support_email(), f"[Support] {subject}", body, reply_to=email):
        log_event(user["id"] if user else None, "support_failed", email)
        return False, "We could not send your message. Please try again later."
    log_event(user["id"] if user else None, "support_sent", email)
    return True, f"Thank you, {name}! We received your message and will reply to {email}."


def authenticate(email: str, password: str) -> tuple:
    """Returns (user_id or None, message)."""
    email = email.strip().lower()
    with closing(_connect()) as conn, conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        generic = "Wrong email or password."
        if row is None:
            # Burn the same time as a real check so timing does not reveal accounts.
            _hash(password, b"\x00" * 16)
            return None, generic
        locked = row["locked_until"]
        if locked and datetime.fromisoformat(locked) > _now():
            return None, f"Too many attempts. Try again in {LOCK_MINUTES} minutes."
        ok = hmac.compare_digest(_hash(password, bytes.fromhex(row["salt"])), row["pw_hash"])
        if ok:
            conn.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
                         (row["id"],))
            if not row["email_verified"]:
                _log(conn, row["id"], "login_unverified", email)
                return None, UNVERIFIED_MESSAGE
            _log(conn, row["id"], "login", email)
            return row["id"], "OK"
        attempts = row["failed_attempts"] + 1
        until = None
        if attempts >= MAX_ATTEMPTS:
            until, attempts = (_now() + timedelta(minutes=LOCK_MINUTES)).isoformat(), 0
        conn.execute("UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                     (attempts, until, row["id"]))
        _log(conn, row["id"], "failed_login", email)
        return None, generic


def get_user(user_id: int) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        return None
    user = dict(row)
    # An expired paid plan falls back to Free.
    if user["plan"] != "free" and user["plan_expires"] \
            and datetime.fromisoformat(user["plan_expires"]) < _now():
        user["plan"] = "free"
    return user


def file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _used(user: dict, only_hash: str | None = None) -> int:
    """Distinct files used in the current allowance window."""
    query = "SELECT COUNT(DISTINCT file_hash) FROM usage WHERE user_id = ?"
    args: list = [user["id"]]
    if user["plan"] != "free" and user["plan_started"]:
        query += " AND created_at >= ?"
        args.append(user["plan_started"])
    if only_hash:
        query += " AND file_hash = ?"
        args.append(only_hash)
    with closing(_connect()) as conn:
        return conn.execute(query, args).fetchone()[0]


def quota(user: dict) -> tuple:
    """Returns (used, limit); limit is None when unlimited."""
    return _used(user), PLANS[user["plan"]]["limit"]


def can_open(user: dict, content: bytes) -> bool:
    used, limit = quota(user)
    return limit is None or used < limit or _used(user, file_hash(content)) > 0


def record_usage(user: dict, content: bytes, name: str) -> None:
    if _used(user, file_hash(content)) > 0:
        return  # same file already counted in this window
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT INTO usage (user_id, file_hash, file_name, created_at) VALUES (?,?,?,?)",
                     (user["id"], file_hash(content), name[:200], _now().isoformat()))
    log_event(user["id"], "analysis", name)


def is_admin(user: dict | None) -> bool:
    """Admin = listed in ADMIN_EMAILS AND email confirmed by a code.

    Without SMTP no email can be confirmed, so admin is off unless you opt in for
    local testing with ALLOW_ADMIN_WITHOUT_EMAIL=1 (never use that on a public server).
    """
    if not user or user["email"] not in ADMIN_EMAILS or not user.get("email_verified"):
        return False
    return email_configured() or os.environ.get("ALLOW_ADMIN_WITHOUT_EMAIL") == "1"


def _activate(conn, user_id: int, plan: str, source: str, amount: float) -> None:
    now = _now()
    started = None if plan == "free" else now.isoformat()
    expires = None if plan == "free" else (now + timedelta(days=PLAN_DAYS)).isoformat()
    conn.execute("UPDATE users SET plan = ?, plan_started = ?, plan_expires = ? WHERE id = ?",
                 (plan, started, expires, user_id))
    if plan != "free":
        conn.execute("INSERT INTO payments (user_id, plan, amount, source, created_at) "
                     "VALUES (?,?,?,?,?)", (user_id, plan, amount, source, now.isoformat()))
    _log(conn, user_id, "plan_change", f"{plan} ({source})")


def set_plan(user_id: int, plan: str, source: str = "admin") -> None:
    """MANUAL grant by an admin (records 0 revenue). Never call this for payments:
    real payments must go through `fulfil_order` so the amount is verified."""
    if plan not in PLANS:
        raise ValueError("Unknown plan")
    if source != "admin":
        raise ValueError("Paid plans are activated only by fulfil_order()")
    with closing(_connect()) as conn, conn:
        _activate(conn, user_id, plan, "admin", 0)


# ---------------------------------------------------------------- orders / payments
def create_order(user_id: int, plan: str) -> dict:
    """Create a pending order; the price always comes from PLANS, never from the client."""
    if plan not in PLANS or PLANS[plan]["price"] <= 0:
        raise ValueError("This plan cannot be purchased.")
    ref = "ord_" + secrets.token_hex(12)
    cents = int(round(PLANS[plan]["price"] * 100))
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT INTO orders (ref, user_id, plan, amount_cents, created_at) "
                     "VALUES (?,?,?,?,?)", (ref, user_id, plan, cents, _now().isoformat()))
        _log(conn, user_id, "order_created", f"{plan} {ref}")
    return {"ref": ref, "plan": plan, "amount_cents": cents}


def get_order(ref: str, user_id: int | None = None) -> dict | None:
    rows = _rows("SELECT * FROM orders WHERE ref = ?" + (" AND user_id = ?" if user_id else ""),
                 (ref, user_id) if user_id else (ref,))
    return rows[0] if rows else None


def fulfil_order(ref: str, txn_id: str, paid_cents: int, currency: str) -> str:
    """Activate the plan for a verified, successful payment. Idempotent and atomic.

    Returns one of: "activated", "already_processed", "unknown_order", "mismatch".
    """
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")  # serialise concurrent / retried webhooks
        try:
            order = conn.execute("SELECT * FROM orders WHERE ref = ?", (ref,)).fetchone()
            if order is None:
                conn.rollback()
                return "unknown_order"
            if order["status"] == "paid" or conn.execute(
                    "SELECT 1 FROM orders WHERE gateway_txn_id = ?", (txn_id,)).fetchone():
                conn.rollback()
                return "already_processed"
            if paid_cents != order["amount_cents"] or currency.upper() != CURRENCY:
                _log(conn, order["user_id"], "payment_mismatch",
                     f"{ref} paid={paid_cents}{currency} expected={order['amount_cents']}")
                conn.commit()
                return "mismatch"
            conn.execute("UPDATE orders SET status='paid', gateway_txn_id=?, paid_at=? WHERE id=?",
                         (txn_id, _now().isoformat(), order["id"]))
            _activate(conn, order["user_id"], order["plan"], "payment", paid_cents / 100)
            conn.commit()
            return "activated"
        except Exception:
            conn.rollback()
            raise


def log_system(action: str, detail: str = "") -> None:
    log_event(None, action, detail)


# ---------------------------------------------------------------- admin queries
def _rows(query: str, args: tuple = ()) -> list:
    with closing(_connect()) as conn:
        return [dict(r) for r in conn.execute(query, args).fetchall()]


def admin_stats() -> dict:
    now = _now()
    ago = lambda days: (now - timedelta(days=days)).isoformat()  # noqa: E731
    one = lambda q, a=(): _rows(q, a)[0]["v"] or 0  # noqa: E731
    active = _rows("SELECT plan FROM users WHERE plan != 'free' AND plan_expires > ?",
                   (now.isoformat(),))
    # MRR counts only subscribers who really paid, not free admin grants.
    paying = _rows("""SELECT u.plan FROM users u WHERE u.plan != 'free' AND u.plan_expires > ?
                      AND EXISTS (SELECT 1 FROM payments p WHERE p.user_id = u.id
                                  AND p.source = 'payment' AND p.created_at >= u.plan_started)""",
                   (now.isoformat(),))
    users = one("SELECT COUNT(*) v FROM users")
    return {
        "users": users,
        "new_7d": one("SELECT COUNT(*) v FROM users WHERE created_at >= ?", (ago(7),)),
        "revenue_total": one("SELECT SUM(amount) v FROM payments"),
        "revenue_30d": one("SELECT SUM(amount) v FROM payments WHERE created_at >= ?", (ago(30),)),
        "active_subs": len(active),
        "mrr": sum(PLANS[r["plan"]]["price"] for r in paying),
        "conversion": (len(active) / users * 100) if users else 0.0,
        "analyses": one("SELECT COUNT(*) v FROM usage"),
    }


def admin_users() -> list:
    return _rows("""SELECT u.id, u.first_name, u.last_name, u.email, u.email_verified, u.plan, u.plan_expires,
                    u.created_at,
                    (SELECT COUNT(DISTINCT file_hash) FROM usage WHERE user_id = u.id) AS files,
                    (SELECT MAX(created_at) FROM activity
                       WHERE user_id = u.id AND action = 'login') AS last_login
                    FROM users u ORDER BY u.id DESC""")


def admin_payments() -> list:
    return _rows("""SELECT p.created_at, u.name, u.email, p.plan, p.amount, p.source
                    FROM payments p JOIN users u ON u.id = p.user_id ORDER BY p.id DESC""")


def admin_activity(limit: int = 300) -> list:
    return _rows("""SELECT a.created_at, COALESCE(u.email, '-') AS email, a.action, a.detail
                    FROM activity a LEFT JOIN users u ON u.id = a.user_id
                    ORDER BY a.id DESC LIMIT ?""", (limit,))
