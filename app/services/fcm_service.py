import base64
import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account
from sqlalchemy.orm import Session

from app.config import BASE_DIR, get_settings
from app.database import SessionLocal
from app.models import DevicePushToken, NotificationLog

logger = logging.getLogger(__name__)
settings = get_settings()

FCM_SCOPES = ["https://www.googleapis.com/auth/firebase.messaging"]
EXPO_PUSH_ENDPOINT = "https://exp.host/--/api/v2/push/send"

_TOKEN_CACHE_LOCK = threading.Lock()
_CACHED_ACCESS_TOKEN: Optional[str] = None
_CACHED_TOKEN_EXPIRY: float = 0.0
_CACHED_PROJECT_ID: Optional[str] = None


def _load_service_account_info() -> Optional[Dict[str, Any]]:
    """
    Loads Firebase service account JSON either from:
      1. FIREBASE_SERVICE_ACCOUNT_JSON env var (raw JSON or base64-encoded JSON), OR
      2. FIREBASE_SERVICE_ACCOUNT_PATH file (default: backend/storage/firebase/service-account.json)
    """
    raw_env = (settings.FIREBASE_SERVICE_ACCOUNT_JSON or "").strip()
    if raw_env:
        try:
            if raw_env.startswith("{"):
                return json.loads(raw_env)
            decoded = base64.b64decode(raw_env).decode("utf-8")
            return json.loads(decoded)
        except Exception as exc:
            logger.error("[FCM] Failed to parse FIREBASE_SERVICE_ACCOUNT_JSON: %s", exc)

    path_str = (settings.FIREBASE_SERVICE_ACCOUNT_PATH or "").strip()
    if path_str:
        candidate = Path(path_str)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.exists() and candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.error("[FCM] Failed to read service account at %s: %s", candidate, exc)

    return None


def reset_fcm_token_cache() -> None:
    global _CACHED_ACCESS_TOKEN, _CACHED_TOKEN_EXPIRY, _CACHED_PROJECT_ID
    with _TOKEN_CACHE_LOCK:
        _CACHED_ACCESS_TOKEN = None
        _CACHED_TOKEN_EXPIRY = 0.0
        _CACHED_PROJECT_ID = None


def is_fcm_configured() -> bool:
    info = _load_service_account_info()
    return bool(info and info.get("private_key") and info.get("client_email"))


def get_fcm_access_token() -> Tuple[str, str]:
    """
    Returns (access_token, project_id) using Google OAuth2 Service Account credentials.
    Caches the Bearer token for 50 minutes just like blumtech-library FcmDirectService.php.
    """
    global _CACHED_ACCESS_TOKEN, _CACHED_TOKEN_EXPIRY, _CACHED_PROJECT_ID

    now = time.monotonic()
    with _TOKEN_CACHE_LOCK:
        if _CACHED_ACCESS_TOKEN and _CACHED_PROJECT_ID and now < _CACHED_TOKEN_EXPIRY:
            return _CACHED_ACCESS_TOKEN, _CACHED_PROJECT_ID

        info = _load_service_account_info()
        if not info:
            raise RuntimeError(
                "Firebase service-account.json not found. Place it at storage/firebase/service-account.json "
                "or set FIREBASE_SERVICE_ACCOUNT_JSON."
            )

        project_id = str(info.get("project_id") or settings.FIREBASE_PROJECT_ID or "").strip()
        if not project_id:
            raise RuntimeError("Firebase project_id is missing in service account credentials.")

        creds = service_account.Credentials.from_service_account_info(info, scopes=FCM_SCOPES)
        creds.refresh(GoogleAuthRequest())
        if not creds.token:
            raise RuntimeError("Failed to fetch Firebase OAuth2 access token.")

        _CACHED_ACCESS_TOKEN = creds.token
        _CACHED_PROJECT_ID = project_id
        _CACHED_TOKEN_EXPIRY = now + 3000.0  # 50 minutes
        return _CACHED_ACCESS_TOKEN, _CACHED_PROJECT_ID


def detect_token_type(token: str) -> str:
    cleaned = (token or "").strip()
    if cleaned.startswith("ExponentPushToken[") or cleaned.startswith("ExpoPushToken["):
        return "expo"
    return "fcm"


def hash_push_token(token: str) -> str:
    return hashlib.sha256((token or "").strip().encode("utf-8")).hexdigest()


def _send_via_expo_push(
    token: str,
    title: str,
    body: str,
    data: Dict[str, Any],
    channel_id: str,
) -> Dict[str, Any]:
    payload = {
        "to": token,
        "title": title,
        "body": body,
        "sound": "default",
        "priority": "high",
        "channelId": channel_id or "adcraft_default",
        "data": data,
    }
    try:
        resp = requests.post(
            EXPO_PUSH_ENDPOINT,
            json=payload,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            timeout=10,
        )
        decoded = resp.json() if resp.content else {}
        ticket = decoded.get("data") if isinstance(decoded, dict) else None
        if isinstance(ticket, list) and ticket:
            ticket = ticket[0]

        if resp.ok and isinstance(ticket, dict) and ticket.get("status") == "ok":
            return {"success": True, "message_id": ticket.get("id"), "invalid_token": False}

        err_msg = ""
        err_code = ""
        if isinstance(ticket, dict):
            err_msg = str(ticket.get("message") or "Expo Push failed")
            details = ticket.get("details") or {}
            err_code = str(details.get("error") or "")
        else:
            err_msg = f"Expo Push HTTP {resp.status_code}"

        invalid = err_code in {"DeviceNotRegistered", "InvalidCredentials"}
        return {"success": False, "error": err_msg, "invalid_token": invalid}
    except Exception as exc:
        logger.warning("[ExpoPush] Exception: %s", exc)
        return {"success": False, "error": str(exc), "invalid_token": False}


def _send_via_fcm_v1(
    token: str,
    title: str,
    body: str,
    data: Dict[str, Any],
    channel_id: str,
    image: Optional[str] = None,
    priority: str = "high",
) -> Dict[str, Any]:
    """
    Sends direct FCM HTTP v1 push using the coaching-firebase-cb2b5 service account.
    Exact Python mirror of blumtech-library FcmDirectService.php.
    """
    try:
        access_token, project_id = get_fcm_access_token()
    except Exception as exc:
        logger.warning("[FCM] Auth failed: %s", exc)
        return {"success": False, "error": str(exc), "invalid_token": False}

    string_data = {
        str(k): (str(v) if isinstance(v, (str, int, float, bool)) else json.dumps(v))
        for k, v in (data or {}).items()
        if v is not None
    }

    notification_obj: Dict[str, Any] = {"title": title, "body": body}
    if image:
        notification_obj["image"] = image

    android_notif: Dict[str, Any] = {
        "channel_id": (channel_id or "adcraft_default").strip(),
        "sound": "default",
    }
    if image:
        android_notif["image"] = image

    payload: Dict[str, Any] = {
        "message": {
            "token": token,
            "notification": notification_obj,
            "data": string_data,
            "android": {
                "priority": "high" if priority == "high" else "normal",
                "notification": android_notif,
            },
            "apns": {
                "headers": {"apns-priority": "10" if priority == "high" else "5"},
                "payload": {"aps": {"sound": "default"}},
            },
        }
    }

    endpoint = f"https://fcm.googleapis.com/v1/projects/{project_id}/messages:send"
    try:
        resp = requests.post(
            endpoint,
            json=payload,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        decoded = resp.json() if resp.content else {}

        if resp.ok:
            return {
                "success": True,
                "message_id": decoded.get("name") if isinstance(decoded, dict) else None,
                "invalid_token": False,
            }

        err_obj = decoded.get("error", {}) if isinstance(decoded, dict) else {}
        details = err_obj.get("details") or []
        err_code = ""
        if isinstance(details, list) and details and isinstance(details[0], dict):
            err_code = str(details[0].get("errorCode") or "")
        if not err_code:
            err_code = str(err_obj.get("status") or "")

        invalid = err_code in {"UNREGISTERED", "INVALID_ARGUMENT", "NOT_FOUND"}
        err_msg = str(err_obj.get("message") or f"FCM HTTP {resp.status_code}")
        logger.warning("[FCM] Send failed (%s): %s", err_code or resp.status_code, err_msg)
        return {"success": False, "error": err_msg, "invalid_token": invalid}
    except Exception as exc:
        logger.error("[FCM] HTTP request exception: %s", exc)
        return {"success": False, "error": str(exc), "invalid_token": False}


def send_push_to_token(
    token: str,
    title: str,
    body: str,
    data: Optional[Dict[str, Any]] = None,
    channel_id: str = "adcraft_default",
    image: Optional[str] = None,
) -> Dict[str, Any]:
    token_type = detect_token_type(token)
    if token_type == "expo":
        return _send_via_expo_push(token, title, body, data or {}, channel_id)
    return _send_via_fcm_v1(token, title, body, data or {}, channel_id, image=image)


def notify_user(
    db: Session,
    user_id: int,
    *,
    category: str,
    title: str,
    body: str,
    data: Optional[Dict[str, Any]] = None,
    channel_id: str = "adcraft_default",
    image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sends push notifications to all active devices registered for `user_id`,
    auto-prunes expired/unregistered tokens, and ALWAYS logs into `NotificationLog`
    so the in-app Notification Center stays up to date.
    """
    payload_data = dict(data or {})
    payload_data.setdefault("category", category)

    tokens: List[DevicePushToken] = (
        db.query(DevicePushToken)
        .filter(DevicePushToken.user_id == user_id, DevicePushToken.enabled.is_(True))
        .all()
    )

    sent = 0
    failed = 0
    last_error: Optional[str] = None
    used_channel = "fcm"
    tokens_to_delete: List[DevicePushToken] = []

    for row in tokens:
        used_channel = row.token_type or detect_token_type(row.token)
        res = send_push_to_token(
            row.token,
            title=title,
            body=body,
            data=payload_data,
            channel_id=channel_id,
            image=image,
        )
        if res.get("success"):
            sent += 1
            row.last_used_at = datetime.now(timezone.utc)
        else:
            failed += 1
            last_error = str(res.get("error") or "Push delivery failed")
            if res.get("invalid_token"):
                tokens_to_delete.append(row)

    for stale in tokens_to_delete:
        logger.info("[FCM] Pruning invalid push token id=%s for user=%s", stale.id, user_id)
        db.delete(stale)

    if not tokens:
        log_status = "skipped"
        log_error = "No registered push device token yet (saved to in-app inbox)."
    elif sent > 0:
        log_status = "sent"
        log_error = None
    else:
        log_status = "failed"
        log_error = last_error

    log_entry = NotificationLog(
        user_id=user_id,
        channel=used_channel,
        category=category,
        title=title[:200],
        body=body,
        data_json=json.dumps(payload_data),
        status=log_status,
        is_read=False,
        error_message=log_error,
    )
    db.add(log_entry)
    db.commit()

    return {
        "success": sent > 0,
        "sent": sent,
        "failed": failed,
        "total_tokens": len(tokens),
        "notification_id": log_entry.id,
        "error": log_error,
    }


def notify_user_async(
    user_id: int,
    *,
    category: str,
    title: str,
    body: str,
    data: Optional[Dict[str, Any]] = None,
    channel_id: str = "adcraft_default",
    image: Optional[str] = None,
) -> None:
    """
    Non-blocking push dispatch so API responses (video status, IG publish, onboarding)
    return instantaneously while FCM delivery completes in the background.
    """
    def _worker() -> None:
        db = SessionLocal()
        try:
            notify_user(
                db,
                user_id,
                category=category,
                title=title,
                body=body,
                data=data,
                channel_id=channel_id,
                image=image,
            )
        except Exception:
            logger.exception("[FCM] Async notify_user failed for user=%s category=%s", user_id, category)
        finally:
            db.close()

    threading.Thread(target=_worker, daemon=True).start()
