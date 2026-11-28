import base64
import hashlib
import hmac
import json
import os
import time
from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from .database import get_db
from .models import User


DEVELOPMENT_SECRET_KEY = "mathmitra-local-development-only"


def get_secret_key() -> str:
    secret_key = os.getenv("MATHMITRA_SECRET_KEY")
    environment = os.getenv("MATHMITRA_ENV", "development").lower()
    if secret_key:
        return secret_key
    if environment in {"development", "test", "testing"}:
        return DEVELOPMENT_SECRET_KEY
    raise RuntimeError(
        "MATHMITRA_SECRET_KEY must be configured outside development."
    )


def validate_secret_configuration() -> None:
    secret_key = os.getenv("MATHMITRA_SECRET_KEY")
    environment = os.getenv("MATHMITRA_ENV", "development").lower()
    if environment not in {"development", "test", "testing"} and not secret_key:
        raise RuntimeError(
            "MATHMITRA_SECRET_KEY must be configured outside development."
        )
    if secret_key is not None and len(secret_key) < 32:
        raise RuntimeError("MATHMITRA_SECRET_KEY must be at least 32 characters.")


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return "pbkdf2_sha256$%d$%s$%s" % (
        200_000,
        base64.urlsafe_b64encode(salt).decode().rstrip("="),
        base64.urlsafe_b64encode(digest).decode().rstrip("="),
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations_text, salt_text, digest_text = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = base64.urlsafe_b64decode(salt_text + "===")
        supplied = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt,
            iterations,
        )
        expected = base64.urlsafe_b64decode(digest_text + "===")
        return hmac.compare_digest(supplied, expected)
    except (TypeError, ValueError):
        return False


def _encode_segment(value: dict) -> str:
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_segment(value: str) -> dict:
    raw = base64.urlsafe_b64decode(value + "===")
    return json.loads(raw)


def create_access_token(user_id: str) -> str:
    header = _encode_segment({"alg": "HS256", "typ": "JWT"})
    payload = _encode_segment(
        {"sub": user_id, "exp": int(time.time()) + 24 * 60 * 60}
    )
    signing_input = f"{header}.{payload}"
    signature = hmac.new(
        get_secret_key().encode(),
        signing_input.encode(),
        hashlib.sha256,
    ).digest()
    signature_text = base64.urlsafe_b64encode(signature).decode().rstrip("=")
    return f"{signing_input}.{signature_text}"


def get_current_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        header_text, payload_text, signature_text = token.split(".")
        signing_input = f"{header_text}.{payload_text}"
        expected = hmac.new(
            get_secret_key().encode(),
            signing_input.encode(),
            hashlib.sha256,
        ).digest()
        supplied = base64.urlsafe_b64decode(signature_text + "===")
        if not hmac.compare_digest(expected, supplied):
            raise HTTPException(status_code=401, detail="Invalid token.")
        payload = _decode_segment(payload_text)
        if payload["exp"] < int(time.time()):
            raise HTTPException(status_code=401, detail="Token expired.")
    except (KeyError, ValueError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Invalid token.")

    user = db.query(User).filter(User.id == payload["sub"]).first()
    if user is None:
        raise HTTPException(status_code=401, detail="User no longer exists.")
    return user


def get_optional_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> User | None:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    try:
        return get_current_user(authorization, db)
    except HTTPException:
        return None
