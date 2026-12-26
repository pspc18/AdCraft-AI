from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
import jwt

from app.config import get_settings

settings = get_settings()


def create_access_token(user_id: int, phone: str) -> str:
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=settings.JWT_EXPIRE_MINUTES)
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "phone": phone,
        "iat": now,
        "exp": expire,
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET,
            algorithms=[settings.JWT_ALGORITHM],
        )
        return payload
    except jwt.PyJWTError:
        return None


def verify_mock_otp(otp: str) -> bool:
    return otp.strip() in {settings.MOCK_OTP, "123456", "1234"}


def create_admin_access_token(username: str, keep_logged_in: bool = True) -> str:
    now = datetime.now(timezone.utc)
    if keep_logged_in:
        expire = now + timedelta(days=3650)  # Persistent session until explicit Sign Out
    else:
        expire = now + timedelta(hours=max(1, int(settings.ADMIN_JWT_EXPIRE_HOURS)))
    payload: Dict[str, Any] = {
        "sub": f"admin:{username}",
        "role": "super_admin",
        "username": username,
        "persistent": keep_logged_in,
        "iat": now,
        "exp": expire,
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_admin_access_token(token: str) -> Optional[Dict[str, Any]]:
    payload = decode_access_token(token)
    if not payload or payload.get("role") != "super_admin":
        return None
    return payload
