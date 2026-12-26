import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import BusinessProfile, DevicePushToken, NotificationLog, User
from app.schemas import (
    MarkReadRequest,
    NotificationItemOut,
    NotificationsListResponse,
    RegisterPushTokenRequest,
    TestPushResponse,
    UnregisterPushTokenRequest,
)
from app.services.fcm_service import (
    detect_token_type,
    hash_push_token,
    is_fcm_configured,
    notify_user,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/notifications", tags=["Push Notifications (FCM)"])
settings = get_settings()


@router.post("/register-token")
def register_push_token(
    payload: RegisterPushTokenRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Registers or refreshes a mobile device's FCM / Expo Push token for the signed-in user.
    If the same token was previously bound to another user on the same device, it is cleanly reassigned.
    """
    cleaned_token = payload.token.strip()
    token_hash = hash_push_token(cleaned_token)
    token_type = payload.token_type or detect_token_type(cleaned_token)
    now = datetime.now(timezone.utc)

    # Remove stale binding if another user logged out on this same physical phone
    db.query(DevicePushToken).filter(
        DevicePushToken.token_hash == token_hash,
        DevicePushToken.user_id != current_user.id,
    ).delete()

    existing = (
        db.query(DevicePushToken)
        .filter(
            DevicePushToken.user_id == current_user.id,
            DevicePushToken.token_hash == token_hash,
        )
        .first()
    )

    if existing is None:
        existing = DevicePushToken(
            user_id=current_user.id,
            token_hash=token_hash,
            token=cleaned_token,
            token_type=token_type,
            platform=payload.platform,
            device_name=(payload.device_name or "")[:120],
            enabled=True,
            last_used_at=now,
        )
        db.add(existing)
    else:
        existing.token = cleaned_token
        existing.token_type = token_type
        existing.platform = payload.platform
        if payload.device_name:
            existing.device_name = payload.device_name[:120]
        existing.enabled = True
        existing.last_used_at = now

    db.commit()
    return {
        "registered": True,
        "token_type": token_type,
        "push_configured": is_fcm_configured(),
    }


@router.post("/unregister-token")
@router.delete("/unregister-token")
def unregister_push_token(
    payload: Optional[UnregisterPushTokenRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Unregisters a specific device token (or all tokens for the user if no token specified).
    Called on Sign Out or when user toggles Push Notifications OFF in Profile.
    """
    q = db.query(DevicePushToken).filter(DevicePushToken.user_id == current_user.id)
    if payload and payload.token and payload.token.strip():
        q = q.filter(DevicePushToken.token_hash == hash_push_token(payload.token))
    deleted = q.delete()
    db.commit()
    return {"unregistered": True, "removed_count": deleted}


@router.get("/history", response_model=NotificationsListResponse)
def list_notifications(
    limit: int = Query(default=60, ge=1, le=150),
    category_group: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> NotificationsListResponse:
    """
    Returns the signed-in user's full workflow Notification Logs & unread count,
    covering Login/OTP, Onboarding, Brand updates, Plan Subscribed/Expiring,
    AI Video/Poster/Banner ready, Instagram Connected/Published, Auto-Pilot, & Daily Ideas.
    """
    group_map: Dict[str, List[str]] = {
        "autopilot": ["autopilot_scheduled", "autopilot_posted", "autopilot_failed"],
        "instagram": ["instagram_connected", "instagram_published"],
        "studio": ["video_ready", "video_failed", "poster_ready", "daily_ideas"],
        "plans": ["plan_activated", "plan_expiring"],
        "account": ["account_login", "otp_login", "brand_ready", "brand_updated", "test_push"],
    }

    q = db.query(NotificationLog).filter(NotificationLog.user_id == current_user.id)
    if category_group and category_group.lower() in group_map:
        q = q.filter(NotificationLog.category.in_(group_map[category_group.lower()]))

    rows = q.order_by(NotificationLog.created_at.desc()).limit(limit).all()

    unread_count = (
        db.query(NotificationLog)
        .filter(
            NotificationLog.user_id == current_user.id,
            NotificationLog.is_read.is_(False),
        )
        .count()
    )

    registered_devices = (
        db.query(DevicePushToken)
        .filter(
            DevicePushToken.user_id == current_user.id,
            DevicePushToken.enabled.is_(True),
        )
        .count()
    )

    items: List[NotificationItemOut] = []
    for row in rows:
        parsed_data: Dict[str, Any] = {}
        try:
            parsed_data = json.loads(row.data_json or "{}")
        except ValueError:
            parsed_data = {}
        items.append(
            NotificationItemOut(
                id=row.id,
                channel=row.channel,
                category=row.category,
                title=row.title,
                body=row.body,
                data=parsed_data,
                status=row.status,
                is_read=bool(row.is_read),
                created_at=row.created_at,
            )
        )

    return NotificationsListResponse(
        items=items,
        unread_count=unread_count,
        push_configured=is_fcm_configured(),
        registered_devices=registered_devices,
    )


@router.post("/mark-read")
def mark_notifications_read(
    payload: Optional[MarkReadRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    q = db.query(NotificationLog).filter(
        NotificationLog.user_id == current_user.id,
        NotificationLog.is_read.is_(False),
    )
    if payload and payload.notification_ids:
        q = q.filter(NotificationLog.id.in_(payload.notification_ids))
    updated = q.update({"is_read": True}, synchronize_session=False)
    db.commit()
    return {"marked_read": updated}


@router.post("/test", response_model=TestPushResponse)
def send_test_push(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TestPushResponse:
    """
    1-Tap FCM Test Notification from Profile Settings to verify end-to-end delivery.
    """
    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == current_user.id)
        .first()
    )
    biz_name = profile.business_name if profile else "AdCraft Studio"
    result = notify_user(
        db,
        current_user.id,
        category="test_push",
        title="🔔 AdCraft AI Push is Live!",
        body=f"Real-time alerts for {biz_name} (HD Video Renders, Instagram Posts & Daily AI Ideas) are active.",
        data={"screen": "Home", "category": "test_push"},
        channel_id="adcraft_default",
    )

    fcm_ready = is_fcm_configured()
    if result["sent"] > 0:
        msg = f"Push sent to {result['sent']} device{'s' if result['sent'] != 1 else ''}!"
    elif result["total_tokens"] == 0:
        msg = "Saved to your in-app Notification Inbox. Grant notification permission on a physical phone to receive system push banners."
    else:
        msg = f"Push attempt failed ({result.get('error') or 'token/config error'}). Saved to in-app inbox."

    return TestPushResponse(
        success=result["sent"] > 0,
        sent=result["sent"],
        failed=result["failed"],
        total_tokens=result["total_tokens"],
        push_configured=fcm_ready,
        message=msg,
    )


@router.post("/daily-ideas-nudge")
def trigger_daily_ideas_nudge(
    x_cron_secret: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Cron-callable endpoint (e.g. 9:00 AM IST daily) to send '3 Fresh AI Poster Ideas Ready!'
    push notifications to all onboarded users with registered devices.
    Secure via header `X-Cron-Secret: <CRON_SECRET>`.
    """
    expected = (settings.CRON_SECRET or "").strip()
    if not expected or (x_cron_secret or "").strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Cron-Secret header.",
        )

    user_ids = [
        row[0]
        for row in db.query(DevicePushToken.user_id)
        .filter(DevicePushToken.enabled.is_(True))
        .distinct()
        .all()
    ]

    total_sent = 0
    total_users = 0
    for uid in user_ids:
        profile = db.query(BusinessProfile).filter(BusinessProfile.user_id == uid).first()
        biz_name = profile.business_name if profile else "your brand"
        res = notify_user(
            db,
            uid,
            category="daily_ideas",
            title="💡 3 Fresh AI Poster Ideas Ready!",
            body=f"Today's competitor-smart poster ideas for {biz_name} are live. Generate a luxury ad in 1 tap!",
            data={"screen": "PosterGenerator", "category": "daily_ideas"},
            channel_id="daily_ideas",
        )
        total_users += 1
        total_sent += res.get("sent", 0)

    return {
        "ok": True,
        "users_notified": total_users,
        "pushes_delivered": total_sent,
    }
