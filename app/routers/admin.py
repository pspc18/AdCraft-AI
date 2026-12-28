import hmac
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR, get_settings
from app.database import get_db
from app.dependencies import get_current_admin
from app.models import (
    AutoPilotSettings,
    BusinessProfile,
    DevicePushToken,
    InstagramConnection,
    NotificationLog,
    ScheduledAutoPost,
    SubscriptionPayment,
    User,
    UserSubscription,
)
from app.services.auth_service import create_admin_access_token
from app.routers.app_version import get_or_create_app_version_config
from app.schemas import AdminAppVersionUpdateRequest
from app.services.autopilot_service import (
    IST_TZ,
    format_date_dmy,
    format_ist_label,
    get_or_create_autopilot_settings,
    get_scheduler_health,
    process_due_autopilot_jobs,
    sync_autopilot_next_runs,
)
from app.services.fcm_service import (
    get_fcm_access_token,
    is_fcm_configured,
    notify_user,
    notify_user_async,
    reset_fcm_token_cache,
)
from app.services.subscription_service import (
    PLAN_CATALOG,
    activate_paid_plan,
    format_inr,
    get_or_create_subscription,
)
from app.services.whatsapp_service import (
    get_whatsapp_config_status,
    save_whatsapp_runtime_config,
    send_whatsapp_message,
)

settings = get_settings()

# Page router mounted at root -> GET /admin
admin_page_router = APIRouter(tags=["Super Admin Web Console"])
# API router mounted under /api -> /api/admin/*
router = APIRouter(prefix="/admin", tags=["Super Admin API"])

TEMPLATE_PATH = BASE_DIR / "app" / "templates" / "admin_dashboard.html"


def _aware_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fmt_dmy(dt: Optional[datetime]) -> str:
    aware = _aware_utc(dt)
    if aware is None:
        return "—"
    return format_date_dmy(aware.astimezone(IST_TZ).date())


def _fmt_ist_dt(dt: Optional[datetime]) -> str:
    aware = _aware_utc(dt)
    if aware is None:
        return "—"
    return format_ist_label(aware)


class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=120)
    keep_logged_in: bool = True


class ToggleUserStatusRequest(BaseModel):
    is_active: bool


class AdminAssignPlanRequest(BaseModel):
    plan_id: Literal["trial", "lite", "growth", "scale"]
    duration_days: Optional[int] = Field(default=None, ge=1, le=365)


class AdminTruncateRequest(BaseModel):
    target: Literal["autopilot_media", "notifications", "both"] = "both"


class AdminBroadcastRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=160)
    body: str = Field(..., min_length=2, max_length=600)
    audience: Literal[
        "all_tokens",
        "all_active",
        "trial",
        "paid",
        "expiring_soon",
        "autopilot_on",
    ] = "all_tokens"
    target_screen: Literal[
        "Home",
        "Subscription",
        "PosterGenerator",
        "VideoCreator",
        "Profile",
        "NotificationLogs",
    ] = "Home"
    image_url: Optional[str] = Field(default=None, max_length=500)


class AdminWhatsAppConfigRequest(BaseModel):
    api_url: str = Field(default="https://int.chatway.in/api/send-msg", max_length=300)
    username: str = Field(..., min_length=1, max_length=120)
    token: str = Field(..., min_length=4, max_length=300)
    test_phone: Optional[str] = Field(default=None, max_length=20)


@admin_page_router.get("/", response_class=HTMLResponse)
@admin_page_router.get("/admin", response_class=HTMLResponse)
def serve_super_admin_dashboard() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        return HTMLResponse(
            "<h1>Super Admin template missing</h1>",
            status_code=500,
        )
    return HTMLResponse(
        content=TEMPLATE_PATH.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@router.post("/login")
def admin_login(payload: AdminLoginRequest) -> Dict[str, Any]:
    ok_user = hmac.compare_digest(payload.username.strip(), settings.ADMIN_USERNAME.strip())
    ok_pass = hmac.compare_digest(payload.password, settings.ADMIN_PASSWORD)
    if not (ok_user and ok_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Super Admin username or password.",
        )
    token = create_admin_access_token(
        settings.ADMIN_USERNAME.strip(),
        keep_logged_in=payload.keep_logged_in,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": settings.ADMIN_USERNAME.strip(),
        "role": "super_admin",
        "keep_logged_in": payload.keep_logged_in,
    }


def _serialize_creation(j: ScheduledAutoPost, user_map: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    has_media = bool(j.media_path and Path(j.media_path).exists())
    has_thumb = bool(j.thumbnail_path and Path(j.thumbnail_path).exists())
    ver = int(j.executed_at.timestamp()) if j.executed_at else j.id
    media_url = f"{settings.API_V1_PREFIX}/autopilot/media/{j.id}?v={ver}" if has_media else None
    thumb_url = (
        f"{settings.API_V1_PREFIX}/autopilot/thumb/{j.id}?v={ver}"
        if has_thumb
        else (media_url if (has_media and j.media_type != "video") else None)
    )
    retry_cnt = int(getattr(j, "retry_count", 0) or 0)
    max_ret = int(getattr(j, "max_retries", 3) or 3)
    status_label = (
        "IG POSTED"
        if j.status == "posted"
        else "READY FOR POST"
        if j.status == "generated_only"
        else (f"QUEUED (RETRY {retry_cnt}/{max_ret})" if retry_cnt > 0 else "IN QUEUE")
        if j.status == "queued"
        else j.status.upper()
    )
    owner = (user_map or {}).get(j.user_id, {})
    return {
        "id": j.id,
        "user_id": j.user_id,
        "user_phone": owner.get("phone", ""),
        "business_name": owner.get("business_name", "—"),
        "media_type": j.media_type,
        "aspect_ratio": j.aspect_ratio,
        "campaign_title": j.campaign_title,
        "offer_text": j.offer_text,
        "status": j.status,
        "status_label": status_label,
        "retry_count": retry_cnt,
        "max_retries": max_ret,
        "media_url": media_url,
        "thumbnail_url": thumb_url,
        "has_file": has_media,
        "instagram_media_id": j.instagram_media_id,
        "instagram_permalink": j.instagram_permalink,
        "error_message": j.error_message,
        "created_ist": _fmt_ist_dt(j.executed_at or j.scheduled_for or j.created_at),
    }


def _build_user_record(
    db: Session,
    user: User,
    profile: Optional[BusinessProfile],
    sub: UserSubscription,
    ap: Optional[AutoPilotSettings],
    ig: Optional[InstagramConnection],
    user_payments: List[SubscriptionPayment],
    user_creations: List[ScheduledAutoPost],
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    expires = _aware_utc(sub.expires_at) or now
    rem_sec = (expires - now).total_seconds()
    is_expired = rem_sec <= 0 or sub.status == "expired"
    days_remaining = 0 if is_expired else max(1, int(math.ceil(rem_sec / 86400.0)))
    plan_cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])

    saved_creations = [
        c for c in user_creations
        if c.status in ("posted", "generated_only") and c.media_path and Path(c.media_path).exists()
    ]
    ap_videos = sum(1 for c in saved_creations if c.media_type == "video")
    ap_images = sum(1 for c in saved_creations if c.media_type != "video")
    ig_posted = sum(1 for c in saved_creations if c.status == "posted")
    revenue_inr = sum(int(p.amount_inr or 0) for p in user_payments)

    ap_enabled = bool(ap.enabled) if ap else False
    v_next = _aware_utc(ap.video_next_run_at) if ap and ap.enabled and ap.video_next_run_at else None
    i_next = _aware_utc(ap.image_next_run_at) if ap and ap.enabled and ap.image_next_run_at else None

    return {
        "id": user.id,
        "phone": user.phone,
        "is_active": bool(getattr(user, "is_active", True)),
        "is_onboarded": bool(user.is_onboarded),
        "joined_dmy": _fmt_dmy(user.created_at),
        "joined_ist": _fmt_ist_dt(user.created_at),
        "business_name": profile.business_name if profile else "Not Onboarded",
        "industry_category": profile.industry_category if profile else "—",
        "tagline": profile.tagline if profile else "",
        "default_language": profile.default_language if profile else "English",
        "brand_tone": profile.brand_tone if profile else "—",
        "primary_color": profile.primary_color if profile else "#6366F1",
        "secondary_color": profile.secondary_color if profile else "#06B6D4",
        "logo_url": f"/api/business/logo/{user.id}" if (profile and profile.logo_path) else None,
        "plan_id": sub.plan_id,
        "plan_name": plan_cfg["name"],
        "plan_status": "expired" if is_expired else "active",
        "is_trial": sub.plan_id == "trial",
        "is_expired": is_expired,
        "due_date_dmy": _fmt_dmy(expires),
        "due_date_ist": _fmt_ist_dt(expires),
        "days_remaining": days_remaining,
        "videos_used": sub.videos_used,
        "videos_limit": sub.videos_limit,
        "images_used": sub.images_used,
        "images_limit": sub.images_limit,
        "instagram_connected": bool(ig and ig.ig_user_id and ig.access_token),
        "instagram_username": ig.username if ig and ig.username else None,
        "autopilot": {
            "enabled": ap_enabled,
            "auto_video_enabled": bool(ap.auto_video_enabled) if ap else False,
            "auto_poster_enabled": bool(ap.auto_poster_enabled) if ap else False,
            "auto_banner_enabled": bool(ap.auto_banner_enabled) if ap else False,
            "video_schedule_mode": ap.video_schedule_mode if ap else "auto",
            "video_preferred_date": ap.video_preferred_date if ap else "",
            "video_preferred_time": ap.video_preferred_time if ap else "07:00 PM",
            "video_repeat_cadence": ap.video_repeat_cadence if ap else "every_2_days",
            "video_auto_instagram_post": bool(ap.video_auto_instagram_post) if ap else True,
            "video_next_run_label": _fmt_ist_dt(v_next) if v_next else None,
            "image_schedule_mode": ap.image_schedule_mode if ap else "auto",
            "image_preferred_date": ap.image_preferred_date if ap else "",
            "image_preferred_time": ap.image_preferred_time if ap else "11:30 AM",
            "image_repeat_cadence": ap.image_repeat_cadence if ap else "daily",
            "image_auto_instagram_post": bool(ap.image_auto_instagram_post) if ap else True,
            "image_next_run_label": _fmt_ist_dt(i_next) if i_next else None,
        },
        "autopilot_videos_saved": ap_videos,
        "autopilot_images_saved": ap_images,
        "autopilot_ig_posted": ig_posted,
        "payments_count": len(user_payments),
        "total_revenue_inr": revenue_inr,
        "total_revenue_display": format_inr(revenue_inr),
    }


@router.get("/overview")
def admin_overview(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    thirty_days_ago = now - timedelta(days=30)

    users = db.query(User).order_by(User.created_at.desc()).all()
    profiles = {p.user_id: p for p in db.query(BusinessProfile).all()}
    ap_map = {a.user_id: a for a in db.query(AutoPilotSettings).all()}
    ig_map = {i.user_id: i for i in db.query(InstagramConnection).all()}
    payments = db.query(SubscriptionPayment).order_by(SubscriptionPayment.created_at.desc()).all()
    creations = db.query(ScheduledAutoPost).order_by(ScheduledAutoPost.created_at.desc()).all()

    total_users = len(users)
    active_users = sum(1 for u in users if getattr(u, "is_active", True))
    inactive_users = total_users - active_users
    onboarded_users = sum(1 for u in users if u.is_onboarded)

    # Ensure every user has a subscription row synced
    subs_by_user: Dict[int, UserSubscription] = {}
    for u in users:
        subs_by_user[u.id] = get_or_create_subscription(db, u)

    plan_counts = {"trial": 0, "lite": 0, "growth": 0, "scale": 0}
    active_trial_count = 0
    expired_trial_count = 0
    paid_active_count = 0
    paid_expired_count = 0
    total_videos_used = 0
    total_images_used = 0

    for u in users:
        sub = subs_by_user[u.id]
        pid = sub.plan_id if sub.plan_id in plan_counts else "trial"
        plan_counts[pid] += 1
        total_videos_used += int(sub.videos_used or 0)
        total_images_used += int(sub.images_used or 0)

        exp = _aware_utc(sub.expires_at) or now
        expired = exp <= now or sub.status == "expired"
        if pid == "trial":
            if expired:
                expired_trial_count += 1
            else:
                active_trial_count += 1
        else:
            if expired:
                paid_expired_count += 1
            else:
                paid_active_count += 1

    # Revenue calculations
    total_revenue_inr = sum(int(p.amount_inr or 0) for p in payments)
    monthly_revenue_inr = sum(
        int(p.amount_inr or 0)
        for p in payments
        if (_aware_utc(p.created_at) or now) >= thirty_days_ago
    )
    revenue_by_plan = {"lite": 0, "growth": 0, "scale": 0}
    purchases_by_plan = {"lite": 0, "growth": 0, "scale": 0}
    for p in payments:
        if p.plan_id in revenue_by_plan:
            revenue_by_plan[p.plan_id] += int(p.amount_inr or 0)
            purchases_by_plan[p.plan_id] += 1

    # 14-day daily revenue trend (IST)
    today_ist = now.astimezone(IST_TZ).date()
    day_buckets: Dict[str, int] = {}
    for d_off in range(13, -1, -1):
        day = today_ist - timedelta(days=d_off)
        day_buckets[day.strftime("%d-%m")] = 0
    for p in payments:
        p_ist = (_aware_utc(p.created_at) or now).astimezone(IST_TZ).date()
        key = p_ist.strftime("%d-%m")
        if key in day_buckets:
            day_buckets[key] += int(p.amount_inr or 0)

    daily_revenue = [{"label": k, "amount": v} for k, v in day_buckets.items()]

    autopilot_active_users = sum(
        1 for u in users
        if getattr(u, "is_active", True) and u.id in ap_map and ap_map[u.id].enabled
    )
    instagram_connected_users = sum(
        1 for i in ig_map.values() if i.ig_user_id and i.access_token
    )

    saved_creations = [
        c for c in creations
        if c.status in ("posted", "generated_only") and c.media_path and Path(c.media_path).exists()
    ]
    ap_videos_saved = sum(1 for c in saved_creations if c.media_type == "video")
    ap_images_saved = sum(1 for c in saved_creations if c.media_type != "video")
    ap_ig_posted = sum(1 for c in saved_creations if c.status == "posted")
    ap_ready_for_post = sum(1 for c in saved_creations if c.status == "generated_only")
    ap_generating = sum(1 for c in creations if c.status == "generating")

    recent_payments = []
    for p in payments[:8]:
        u = next((x for x in users if x.id == p.user_id), None)
        prof = profiles.get(p.user_id)
        recent_payments.append({
            "id": p.id,
            "user_id": p.user_id,
            "phone": u.phone if u else "—",
            "business_name": prof.business_name if prof else "—",
            "plan_id": p.plan_id,
            "plan_name": p.plan_name,
            "amount_inr": p.amount_inr,
            "amount_display": format_inr(p.amount_inr),
            "invoice_code": p.invoice_code,
            "status": p.status,
            "created_ist": _fmt_ist_dt(p.created_at),
        })

    return {
        "kpis": {
            "total_revenue_inr": total_revenue_inr,
            "total_revenue_display": format_inr(total_revenue_inr),
            "monthly_revenue_inr": monthly_revenue_inr,
            "monthly_revenue_display": format_inr(monthly_revenue_inr),
            "total_paid_transactions": len(payments),
            "total_users": total_users,
            "active_users": active_users,
            "inactive_users": inactive_users,
            "onboarded_users": onboarded_users,
            "paid_subscribers": plan_counts["lite"] + plan_counts["growth"] + plan_counts["scale"],
            "paid_active_count": paid_active_count,
            "paid_expired_count": paid_expired_count,
            "trial_users": plan_counts["trial"],
            "active_trial_count": active_trial_count,
            "expired_trial_count": expired_trial_count,
            "autopilot_active_users": autopilot_active_users,
            "instagram_connected_users": instagram_connected_users,
            "total_videos_used": total_videos_used,
            "total_images_used": total_images_used,
            "autopilot_videos_saved": ap_videos_saved,
            "autopilot_images_saved": ap_images_saved,
            "autopilot_ig_posted": ap_ig_posted,
            "autopilot_ready_for_post": ap_ready_for_post,
            "autopilot_generating": ap_generating,
        },
        "plan_breakdown": [
            {
                "plan_id": "trial",
                "name": "7-Day Free Trial",
                "price_inr": 0,
                "users_count": plan_counts["trial"],
                "active_count": active_trial_count,
                "expired_count": expired_trial_count,
                "purchases_count": 0,
                "revenue_inr": 0,
                "revenue_display": "₹0",
            },
            {
                "plan_id": "lite",
                "name": "Lite (₹899)",
                "price_inr": 899,
                "users_count": plan_counts["lite"],
                "purchases_count": purchases_by_plan["lite"],
                "revenue_inr": revenue_by_plan["lite"],
                "revenue_display": format_inr(revenue_by_plan["lite"]),
            },
            {
                "plan_id": "growth",
                "name": "Growth (₹2,100)",
                "price_inr": 2100,
                "users_count": plan_counts["growth"],
                "purchases_count": purchases_by_plan["growth"],
                "revenue_inr": revenue_by_plan["growth"],
                "revenue_display": format_inr(revenue_by_plan["growth"]),
            },
            {
                "plan_id": "scale",
                "name": "Scale (₹6,700)",
                "price_inr": 6700,
                "users_count": plan_counts["scale"],
                "purchases_count": purchases_by_plan["scale"],
                "revenue_inr": revenue_by_plan["scale"],
                "revenue_display": format_inr(revenue_by_plan["scale"]),
            },
        ],
        "daily_revenue": daily_revenue,
        "recent_payments": recent_payments,
    }


@router.get("/users")
def admin_list_users(
    q: str = Query(default=""),
    plan: str = Query(default="all"),
    account_status: str = Query(default="all"),
    autopilot: str = Query(default="all"),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = db.query(User).order_by(User.created_at.desc()).all()
    profiles = {p.user_id: p for p in db.query(BusinessProfile).all()}
    ap_map = {a.user_id: a for a in db.query(AutoPilotSettings).all()}
    ig_map = {i.user_id: i for i in db.query(InstagramConnection).all()}

    payments_by_user: Dict[int, List[SubscriptionPayment]] = {}
    for p in db.query(SubscriptionPayment).all():
        payments_by_user.setdefault(p.user_id, []).append(p)

    creations_by_user: Dict[int, List[ScheduledAutoPost]] = {}
    for c in db.query(ScheduledAutoPost).all():
        creations_by_user.setdefault(c.user_id, []).append(c)

    q_low = q.strip().lower()
    records: List[Dict[str, Any]] = []
    for u in users:
        sub = get_or_create_subscription(db, u)
        rec = _build_user_record(
            db,
            u,
            profiles.get(u.id),
            sub,
            ap_map.get(u.id),
            ig_map.get(u.id),
            payments_by_user.get(u.id, []),
            creations_by_user.get(u.id, []),
        )

        if q_low:
            hay = f"{rec['phone']} {rec['business_name']} {rec['industry_category']} {rec['instagram_username'] or ''}".lower()
            if q_low not in hay:
                continue
        if plan != "all":
            if plan == "paid" and rec["plan_id"] == "trial":
                continue
            elif plan != "paid" and rec["plan_id"] != plan:
                continue
        if account_status == "active" and not rec["is_active"]:
            continue
        if account_status == "inactive" and rec["is_active"]:
            continue
        if autopilot == "on" and not rec["autopilot"]["enabled"]:
            continue
        if autopilot == "off" and rec["autopilot"]["enabled"]:
            continue

        records.append(rec)

    return {"total": len(records), "users": records}


@router.get("/users/{user_id}")
def admin_user_detail(
    user_id: int,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")

    profile = db.query(BusinessProfile).filter(BusinessProfile.user_id == user_id).first()
    sub = get_or_create_subscription(db, user)
    ap = get_or_create_autopilot_settings(db, user_id)
    ig = db.query(InstagramConnection).filter(InstagramConnection.user_id == user_id).first()
    payments = (
        db.query(SubscriptionPayment)
        .filter(SubscriptionPayment.user_id == user_id)
        .order_by(SubscriptionPayment.created_at.desc())
        .all()
    )
    creations = (
        db.query(ScheduledAutoPost)
        .filter(
            ScheduledAutoPost.user_id == user_id,
            ScheduledAutoPost.status != "cancelled",
        )
        .order_by(ScheduledAutoPost.created_at.desc())
        .limit(30)
        .all()
    )
    notifs = (
        db.query(NotificationLog)
        .filter(NotificationLog.user_id == user_id)
        .order_by(NotificationLog.created_at.desc())
        .limit(25)
        .all()
    )

    user_map = {user.id: {"phone": user.phone, "business_name": profile.business_name if profile else "—"}}
    summary = _build_user_record(db, user, profile, sub, ap, ig, payments, creations)
    return {
        "user": summary,
        "creations": [_serialize_creation(c, user_map) for c in creations],
        "payments": [
            {
                "id": p.id,
                "plan_id": p.plan_id,
                "plan_name": p.plan_name,
                "amount_inr": p.amount_inr,
                "amount_display": format_inr(p.amount_inr),
                "duration_days": p.duration_days,
                "invoice_code": p.invoice_code,
                "status": p.status,
                "created_ist": _fmt_ist_dt(p.created_at),
            }
            for p in payments
        ],
        "notifications": [
            {
                "id": n.id,
                "channel": n.channel,
                "category": n.category,
                "title": n.title,
                "body": n.body,
                "status": n.status,
                "created_ist": _fmt_ist_dt(n.created_at),
            }
            for n in notifs
        ],
    }


@router.patch("/users/{user_id}/status")
def admin_toggle_user_status(
    user_id: int,
    payload: ToggleUserStatusRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Activates or deactivates a user account.
    Deactivating sets `is_active = False`, which causes `get_current_user` to immediately
    return HTTP 401 so the user's mobile app auto-logs out on their next request!
    """
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")

    user.is_active = payload.is_active
    db.add(
        NotificationLog(
            user_id=user.id,
            channel="in_app",
            category="account_login",
            title="🔒 Account Deactivated by Admin" if not payload.is_active else "✅ Account Reactivated by Admin",
            body=(
                "Your studio account was marked inactive by Super Admin and signed out automatically."
                if not payload.is_active
                else "Your studio account has been reactivated by Super Admin. You can sign in now."
            ),
            data_json=json.dumps({"screen": "Home", "is_active": payload.is_active}),
            status="sent",
            is_read=False,
        )
    )
    db.commit()

    if payload.is_active:
        notify_user_async(
            user.id,
            category="account_login",
            title="✅ Account Reactivated!",
            body="Your AdCraft AI Studio account is active again. Welcome back!",
            data={"screen": "Home"},
        )

    return {
        "ok": True,
        "user_id": user.id,
        "phone": user.phone,
        "is_active": bool(user.is_active),
        "message": (
            f"User +91 {user.phone} deactivated — they will be auto-logged out immediately."
            if not payload.is_active
            else f"User +91 {user.phone} reactivated."
        ),
    }


@router.post("/users/{user_id}/plan")
def admin_assign_user_plan(
    user_id: int,
    payload: AdminAssignPlanRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")

    if payload.plan_id == "trial":
        sub = get_or_create_subscription(db, user)
        cfg = PLAN_CATALOG["trial"]
        days = payload.duration_days or cfg["duration_days"]
        now = datetime.now(timezone.utc)
        sub.plan_id = "trial"
        sub.status = "active"
        sub.started_at = now
        sub.expires_at = now + timedelta(days=days)
        sub.videos_limit = cfg["videos_limit"]
        sub.videos_used = 0
        sub.images_limit = cfg["images_limit"]
        sub.images_used = 0
        sub.free_edits_per_video = cfg["free_edits_per_video"]
        sub.ad_credit_inr = 0
        db.commit()
    else:
        activate_paid_plan(db, user, payload.plan_id)

    ap = db.query(AutoPilotSettings).filter(AutoPilotSettings.user_id == user.id).first()
    if ap and ap.enabled:
        sync_autopilot_next_runs(db, user, ap)

    return {
        "ok": True,
        "message": f"Plan updated to {PLAN_CATALOG[payload.plan_id]['name']} for +91 {user.phone}.",
    }


@router.get("/queues")
def admin_queues_and_media(
    media_type: str = Query(default="all"),
    status_filter: str = Query(default="all"),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = {u.id: u for u in db.query(User).all()}
    profiles = {p.user_id: p for p in db.query(BusinessProfile).all()}
    ig_map = {i.user_id: i for i in db.query(InstagramConnection).all()}

    user_meta = {
        uid: {
            "phone": u.phone,
            "business_name": profiles[uid].business_name if uid in profiles else "Not Onboarded",
        }
        for uid, u in users.items()
    }

    # 1) Active Auto-Pilot Armed Schedule Queue (only users with non-expired plan & remaining credits)
    now_utc = datetime.now(timezone.utc)
    active_ap_rows = (
        db.query(AutoPilotSettings)
        .filter(AutoPilotSettings.enabled.is_(True))
        .all()
    )
    armed_queue: List[Dict[str, Any]] = []
    for ap in active_ap_rows:
        u = users.get(ap.user_id)
        if u is None:
            continue
        sub = get_or_create_subscription(db, u)
        plan_exp = _aware_utc(sub.expires_at)
        is_plan_expired = sub.status == "expired" or (plan_exp is not None and plan_exp <= now_utc)
        v_rem = max(0, sub.videos_limit - sub.videos_used)
        i_rem = max(0, sub.images_limit - sub.images_used)
        ig = ig_map.get(u.id)
        prof = profiles.get(u.id)
        v_next = _aware_utc(ap.video_next_run_at) if (ap.video_next_run_at and not is_plan_expired and v_rem > 0) else None
        i_next = _aware_utc(ap.image_next_run_at) if (ap.image_next_run_at and not is_plan_expired and i_rem > 0) else None
        armed_queue.append({
            "user_id": u.id,
            "phone": u.phone,
            "is_active": bool(getattr(u, "is_active", True)),
            "business_name": prof.business_name if prof else "Not Onboarded",
            "industry_category": prof.industry_category if prof else "—",
            "plan_name": (
                f"{PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG['trial'])['name']} (EXPIRED)"
                if is_plan_expired
                else PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])["name"]
            ),
            "videos_remaining": v_rem,
            "images_remaining": i_rem,
            "instagram_connected": bool(ig and ig.ig_user_id and ig.access_token),
            "instagram_username": ig.username if ig and ig.username else None,
            "auto_video_enabled": bool(ap.auto_video_enabled and v_rem > 0 and not is_plan_expired),
            "video_schedule_mode": ap.video_schedule_mode,
            "video_preferred_date": ap.video_preferred_date,
            "video_preferred_time": ap.video_preferred_time,
            "video_auto_instagram_post": bool(ap.video_auto_instagram_post),
            "video_next_run_label": _fmt_ist_dt(v_next) if v_next else "—",
            "auto_poster_enabled": bool(ap.auto_poster_enabled and i_rem > 0 and not is_plan_expired),
            "auto_banner_enabled": bool(ap.auto_banner_enabled and i_rem > 0 and not is_plan_expired),
            "image_schedule_mode": ap.image_schedule_mode,
            "image_preferred_date": ap.image_preferred_date,
            "image_preferred_time": ap.image_preferred_time,
            "image_auto_instagram_post": bool(ap.image_auto_instagram_post),
            "image_next_run_label": _fmt_ist_dt(i_next) if i_next else "—",
            "last_run_label": _fmt_ist_dt(ap.last_run_at) if ap.last_run_at else "Never",
        })

    # 2) Generated Media Creations Queue / Log
    q = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.status != "cancelled")
    if media_type in ("video", "poster", "banner"):
        q = q.filter(ScheduledAutoPost.media_type == media_type)
    if status_filter in ("queued", "posted", "generated_only", "generating", "failed"):
        q = q.filter(ScheduledAutoPost.status == status_filter)

    rows = q.order_by(ScheduledAutoPost.created_at.desc()).limit(60).all()
    creations_list = [_serialize_creation(r, user_meta) for r in rows]

    return {
        "scheduler": get_scheduler_health(),
        "armed_queue": armed_queue,
        "creations": creations_list,
    }


@router.post("/queues/tick")
def admin_trigger_scheduler_tick(
    _admin: Dict[str, Any] = Depends(get_current_admin),
) -> Dict[str, Any]:
    dispatched = process_due_autopilot_jobs()
    return {
        "ok": True,
        "dispatched": dispatched,
        "message": (
            f"Queued {dispatched} due/recovered Auto-Pilot job{'s' if dispatched != 1 else ''} into FIFO worker."
            if dispatched > 0
            else "Queue checked — no due or stuck jobs right now."
        ),
    }


@router.post("/queues/retry/{job_id}")
def admin_retry_autopilot_job(
    job_id: int,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    from app.services.autopilot_service import _QUEUE_WAKE_EVENT

    job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Auto-Pilot job not found.")
    job.status = "queued"
    job.retry_count = 0
    job.next_retry_at = None
    job.error_message = "Manually re-queued by Super Admin."
    db.commit()
    _QUEUE_WAKE_EVENT.set()
    return {
        "ok": True,
        "message": f"Job #{job.id} ('{job.campaign_title}') re-queued in FIFO worker!",
    }


@router.get("/revenue")
def admin_revenue_ledger(
    plan: str = Query(default="all"),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = {u.id: u for u in db.query(User).all()}
    profiles = {p.user_id: p for p in db.query(BusinessProfile).all()}

    q = db.query(SubscriptionPayment)
    if plan in ("lite", "growth", "scale"):
        q = q.filter(SubscriptionPayment.plan_id == plan)
    rows = q.order_by(SubscriptionPayment.created_at.desc()).limit(200).all()

    total_inr = sum(int(r.amount_inr or 0) for r in rows)
    items = []
    for r in rows:
        u = users.get(r.user_id)
        prof = profiles.get(r.user_id)
        items.append({
            "id": r.id,
            "user_id": r.user_id,
            "phone": u.phone if u else "—",
            "business_name": prof.business_name if prof else "—",
            "plan_id": r.plan_id,
            "plan_name": r.plan_name,
            "amount_inr": r.amount_inr,
            "amount_display": format_inr(r.amount_inr),
            "duration_days": r.duration_days,
            "invoice_code": r.invoice_code,
            "status": r.status,
            "created_ist": _fmt_ist_dt(r.created_at),
        })

    return {
        "total_revenue_inr": total_inr,
        "total_revenue_display": format_inr(total_inr),
        "count": len(items),
        "transactions": items,
    }


@router.get("/notifications")
def admin_notifications_log(
    category: str = Query(default="all"),
    limit: int = Query(default=80, ge=1, le=200),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = {u.id: u for u in db.query(User).all()}
    profiles = {p.user_id: p for p in db.query(BusinessProfile).all()}

    q = db.query(NotificationLog)
    if category != "all":
        q = q.filter(NotificationLog.category == category)
    rows = q.order_by(NotificationLog.created_at.desc()).limit(limit).all()

    items = []
    for n in rows:
        u = users.get(n.user_id) if n.user_id else None
        prof = profiles.get(n.user_id) if n.user_id else None
        items.append({
            "id": n.id,
            "user_id": n.user_id,
            "phone": u.phone if u else "Guest / OTP",
            "business_name": prof.business_name if prof else "—",
            "channel": n.channel,
            "category": n.category,
            "title": n.title,
            "body": n.body,
            "status": n.status,
            "error_message": n.error_message,
            "created_ist": _fmt_ist_dt(n.created_at),
        })

    return {"count": len(items), "items": items}


@router.post("/maintenance/truncate")
def admin_truncate_logs_and_media(
    payload: AdminTruncateRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Truncates Auto-Pilot generated media records (+ disk files) and/or Workflow
    Notification Logs cleanly from SQLite.
    """
    deleted_media_rows = 0
    deleted_files = 0
    deleted_notif_rows = 0

    if payload.target in ("autopilot_media", "both"):
        rows = db.query(ScheduledAutoPost).all()
        for r in rows:
            for p_str in (r.media_path, r.thumbnail_path):
                if p_str:
                    try:
                        fp = Path(p_str)
                        if fp.exists() and fp.is_file():
                            fp.unlink(missing_ok=True)
                            deleted_files += 1
                    except OSError:
                        pass
        deleted_media_rows = db.query(ScheduledAutoPost).delete()
        # Clean up any orphaned files inside AUTOPILOT_MEDIA_DIR
        if settings.AUTOPILOT_MEDIA_DIR.exists():
            for fp in settings.AUTOPILOT_MEDIA_DIR.rglob("*"):
                if fp.is_file():
                    try:
                        fp.unlink(missing_ok=True)
                        deleted_files += 1
                    except OSError:
                        pass

    if payload.target in ("notifications", "both"):
        deleted_notif_rows = db.query(NotificationLog).delete()

    db.commit()
    return {
        "ok": True,
        "deleted_media_rows": deleted_media_rows,
        "deleted_files": deleted_files,
        "deleted_notif_rows": deleted_notif_rows,
        "message": (
            f"Truncated {deleted_media_rows} Auto-Pilot media record(s) ({deleted_files} file(s)) "
            f"and {deleted_notif_rows} notification log(s)."
        ),
    }


def _resolve_broadcast_target_users(
    db: Session,
    audience: str,
) -> List[User]:
    now_utc = datetime.now(timezone.utc)
    active_users = db.query(User).filter(User.is_active.is_(True)).all()
    if audience == "all_active":
        return active_users

    token_user_ids = {
        row[0]
        for row in db.query(DevicePushToken.user_id)
        .filter(DevicePushToken.enabled.is_(True))
        .distinct()
        .all()
    }
    if audience == "all_tokens":
        return [u for u in active_users if u.id in token_user_ids]

    if audience == "autopilot_on":
        ap_user_ids = {
            row[0]
            for row in db.query(AutoPilotSettings.user_id)
            .filter(AutoPilotSettings.enabled.is_(True))
            .all()
        }
        return [u for u in active_users if u.id in ap_user_ids]

    matched: List[User] = []
    for u in active_users:
        sub = get_or_create_subscription(db, u)
        exp = _aware_utc(sub.expires_at) or now_utc
        rem_days = (exp - now_utc).total_seconds() / 86400.0
        if audience == "trial" and sub.plan_id == "trial":
            matched.append(u)
        elif audience == "paid" and sub.plan_id in ("lite", "growth", "scale"):
            matched.append(u)
        elif audience == "expiring_soon" and rem_days <= 3.0:
            matched.append(u)
    return matched


@router.get("/broadcast/stats")
def admin_broadcast_stats(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users_map = {u.id: u for u in db.query(User).all()}
    profiles_map = {p.user_id: p for p in db.query(BusinessProfile).all()}

    tokens = (
        db.query(DevicePushToken)
        .filter(DevicePushToken.enabled.is_(True))
        .order_by(DevicePushToken.last_used_at.desc())
        .all()
    )
    fcm_cnt = sum(1 for t in tokens if (t.token_type or "fcm") == "fcm")
    expo_cnt = sum(1 for t in tokens if t.token_type == "expo")
    unique_token_users = len({t.user_id for t in tokens})

    devices = []
    for t in tokens[:100]:
        u = users_map.get(t.user_id)
        prof = profiles_map.get(t.user_id)
        raw_tok = t.token or ""
        masked = f"{raw_tok[:12]}…{raw_tok[-8:]}" if len(raw_tok) > 24 else raw_tok
        devices.append({
            "id": t.id,
            "user_id": t.user_id,
            "phone": u.phone if u else "—",
            "business_name": prof.business_name if prof else "Not Onboarded",
            "platform": t.platform or "android",
            "token_type": (t.token_type or "fcm").upper(),
            "device_name": t.device_name or "Mobile Device",
            "token_preview": masked,
            "last_used_ist": _fmt_ist_dt(t.last_used_at or t.created_at),
        })

    audiences = {
        "all_tokens": len(_resolve_broadcast_target_users(db, "all_tokens")),
        "all_active": len(_resolve_broadcast_target_users(db, "all_active")),
        "trial": len(_resolve_broadcast_target_users(db, "trial")),
        "paid": len(_resolve_broadcast_target_users(db, "paid")),
        "expiring_soon": len(_resolve_broadcast_target_users(db, "expiring_soon")),
        "autopilot_on": len(_resolve_broadcast_target_users(db, "autopilot_on")),
    }

    # Aggregate recent broadcast campaigns by broadcast_id
    bc_logs = (
        db.query(NotificationLog)
        .filter(NotificationLog.category == "admin_broadcast")
        .order_by(NotificationLog.created_at.desc())
        .limit(200)
        .all()
    )
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in bc_logs:
        parsed: Dict[str, Any] = {}
        try:
            parsed = json.loads(row.data_json or "{}")
        except ValueError:
            parsed = {}
        bid = str(parsed.get("broadcast_id") or f"single-{row.id}")
        if bid not in grouped:
            grouped[bid] = {
                "broadcast_id": bid,
                "title": row.title,
                "body": row.body,
                "audience": parsed.get("audience", "all_tokens"),
                "target_screen": parsed.get("screen", "Home"),
                "created_ist": _fmt_ist_dt(row.created_at),
                "total": 0,
                "sent": 0,
                "in_app": 0,
                "failed": 0,
            }
        g = grouped[bid]
        g["total"] += 1
        if row.status == "sent":
            g["sent"] += 1
        elif row.status == "failed":
            g["failed"] += 1
        else:
            g["in_app"] += 1

    return {
        "fcm_configured": is_fcm_configured(),
        "whatsapp": get_whatsapp_config_status(),
        "total_tokens": len(tokens),
        "fcm_tokens": fcm_cnt,
        "expo_tokens": expo_cnt,
        "users_with_tokens": unique_token_users,
        "audiences": audiences,
        "devices": devices,
        "recent_broadcasts": list(grouped.values())[:20],
    }


@router.post("/broadcast/send")
def admin_send_broadcast(
    payload: AdminBroadcastRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Broadcasts a push notification (FCM HTTP v1 + Expo Push + In-App Inbox) across
    all available registered device tokens / selected user segment.
    """
    import uuid as _uuid

    targets = _resolve_broadcast_target_users(db, payload.audience)
    if not targets:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No users with registered push tokens found yet. Select 'All Active Users' to deliver to everyone's In-App Inbox + any registered tokens."
                if payload.audience == "all_tokens"
                else "No matching active users found for the selected audience."
            ),
        )

    broadcast_id = f"bc_{_uuid.uuid4().hex[:10]}"
    clean_img = (payload.image_url or "").strip()
    if clean_img and not clean_img.startswith("https://"):
        clean_img = ""

    total_tokens = 0
    push_sent = 0
    push_failed = 0
    in_app_only = 0

    for u in targets:
        res = notify_user(
            db,
            u.id,
            category="admin_broadcast",
            title=payload.title.strip(),
            body=payload.body.strip(),
            data={
                "screen": payload.target_screen,
                "broadcast_id": broadcast_id,
                "audience": payload.audience,
            },
            channel_id="adcraft_default",
            image=clean_img or None,
        )
        toks = int(res.get("total_tokens", 0))
        total_tokens += toks
        push_sent += int(res.get("sent", 0))
        push_failed += int(res.get("failed", 0))
        if toks == 0:
            in_app_only += 1

    return {
        "ok": True,
        "broadcast_id": broadcast_id,
        "targeted_users": len(targets),
        "total_tokens": total_tokens,
        "push_sent": push_sent,
        "push_failed": push_failed,
        "in_app_only": in_app_only,
        "message": (
            f"Broadcast delivered to {len(targets)} user(s): "
            f"{push_sent} device push(es) sent, {in_app_only} in-app inbox, {push_failed} failed."
        ),
    }


@router.post("/broadcast/upload-fcm-config")
async def admin_upload_fcm_service_account(
    file: UploadFile = File(...),
    _admin: Dict[str, Any] = Depends(get_current_admin),
) -> Dict[str, Any]:
    """
    Securely uploads Firebase `service-account.json` over HTTPS directly to the server's
    `storage/firebase/service-account.json` (zero secrets in Git!) and verifies live OAuth2.
    """
    raw = await file.read()
    if not raw or len(raw) > 256 * 1024:
        raise HTTPException(status_code=400, detail="Invalid file size (expected JSON < 256 KB).")

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON file: {exc}") from exc

    required_keys = ("type", "project_id", "private_key", "client_email")
    missing = [k for k in required_keys if not parsed.get(k)]
    if missing or parsed.get("type") != "service_account":
        raise HTTPException(
            status_code=400,
            detail=f"Not a valid Firebase service-account.json (missing: {', '.join(missing) or 'type=service_account'}).",
        )

    dest = Path(settings.FIREBASE_SERVICE_ACCOUNT_PATH)
    if not dest.is_absolute():
        dest = BASE_DIR / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)

    reset_fcm_token_cache()
    try:
        _tok, project_id = get_fcm_access_token()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Saved file, but Firebase OAuth2 verification failed: {exc}",
        ) from exc

    return {
        "ok": True,
        "project_id": project_id,
        "client_email": parsed.get("client_email"),
        "fcm_configured": True,
        "message": f"Firebase FCM HTTP v1 connected & verified for project '{project_id}'!",
    }


@router.post("/broadcast/whatsapp-config")
def admin_save_whatsapp_config(
    payload: AdminWhatsAppConfigRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
) -> Dict[str, Any]:
    """
    Saves Chatway WhatsApp OTP Gateway credentials securely to `storage/whatsapp_config.json`
    (zero secrets in Git!) so real random 6-digit WhatsApp OTPs work live immediately.
    """
    try:
        st = save_whatsapp_runtime_config(
            api_url=payload.api_url,
            username=payload.username,
            token=payload.token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    test_msg = ""
    if payload.test_phone and payload.test_phone.strip():
        res = send_whatsapp_message(
            payload.test_phone.strip(),
            "✅ *AdCraft AI Studio* — WhatsApp OTP Gateway is now LIVE and verified!",
        )
        if res.get("status") != "success":
            raise HTTPException(
                status_code=400,
                detail=f"Saved credentials, but live WhatsApp test failed: {res.get('message')}",
            )
        test_msg = f" & test message delivered to {payload.test_phone.strip()}!"

    return {
        "ok": True,
        "whatsapp": st,
        "message": f"WhatsApp OTP Gateway (Chatway) saved & active{test_msg}",
    }


@router.get("/app-version")
def admin_get_app_version(
    platform: str = Query(default="android"),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    cfg = get_or_create_app_version_config(db, platform)
    return {
        "platform": cfg.platform,
        "latest_version": cfg.latest_version,
        "latest_version_code": int(cfg.latest_version_code or 1),
        "min_supported_version": cfg.min_supported_version,
        "force_update": bool(cfg.force_update),
        "is_active": bool(cfg.is_active),
        "update_title": cfg.update_title,
        "update_message": cfg.update_message,
        "release_notes": cfg.release_notes,
        "store_url": cfg.store_url,
        "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
    }


@router.post("/app-version")
def admin_save_app_version(
    payload: AdminAppVersionUpdateRequest,
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    cfg = get_or_create_app_version_config(db, payload.platform)
    cfg.latest_version = payload.latest_version.strip()
    cfg.latest_version_code = int(payload.latest_version_code)
    cfg.min_supported_version = payload.min_supported_version.strip()
    cfg.force_update = bool(payload.force_update)
    cfg.is_active = bool(payload.is_active)
    cfg.update_title = payload.update_title.strip()
    cfg.update_message = payload.update_message.strip()
    cfg.release_notes = payload.release_notes.strip()
    cfg.store_url = payload.store_url.strip()
    db.commit()
    db.refresh(cfg)

    push_sent = 0
    push_failed = 0
    targeted_users = 0
    if payload.send_push_notification and cfg.is_active:
        active_users = db.query(User).filter(User.is_active.is_(True)).all()
        targeted_users = len(active_users)
        push_title = (
            f"🔒 Mandatory Update v{cfg.latest_version}"
            if cfg.force_update
            else f"🚀 {cfg.update_title or f'New Update v{cfg.latest_version}'}"
        )[:120]
        push_body = (
            cfg.update_message
            or f"Version {cfg.latest_version} is now available on Play Store. Tap to update now!"
        )[:220]
        for u in active_users:
            try:
                res = notify_user(
                    db,
                    u.id,
                    category="app_update",
                    title=push_title,
                    body=push_body,
                    data={
                        "type": "app_update",
                        "platform": cfg.platform,
                        "latest_version": cfg.latest_version,
                        "latest_version_code": str(cfg.latest_version_code),
                        "force_update": "true" if cfg.force_update else "false",
                        "store_url": cfg.store_url,
                    },
                    channel_id="adcraft_default",
                )
                push_sent += int(res.get("sent", 0))
                push_failed += int(res.get("failed", 0))
            except Exception:
                push_failed += 1

    mode_lbl = "FORCE UPDATE (Mandatory)" if cfg.force_update else "OPTIONAL (Update Now + Later)"
    push_note = (
        f" • Push sent to {push_sent} device(s)"
        if payload.send_push_notification and cfg.is_active
        else ""
    )
    return {
        "ok": True,
        "push_sent": push_sent,
        "push_failed": push_failed,
        "targeted_users": targeted_users,
        "config": {
            "platform": cfg.platform,
            "latest_version": cfg.latest_version,
            "latest_version_code": int(cfg.latest_version_code or 1),
            "min_supported_version": cfg.min_supported_version,
            "force_update": bool(cfg.force_update),
            "is_active": bool(cfg.is_active),
            "update_title": cfg.update_title,
            "update_message": cfg.update_message,
            "release_notes": cfg.release_notes,
            "store_url": cfg.store_url,
            "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
        },
        "message": f"Saved {cfg.platform.upper()} v{cfg.latest_version} — {mode_lbl}{push_note}!",
    }
