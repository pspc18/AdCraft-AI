import math
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models import NotificationLog, SubscriptionPayment, User, UserSubscription
from app.schemas import (
    PlanCatalogItemOut,
    PlanFeaturesOut,
    SubscriptionPaymentOut,
    SubscriptionStatusResponse,
)
from app.services.fcm_service import notify_user_async

PlanId = Literal["trial", "lite", "growth", "scale"]

PLAN_CATALOG: Dict[str, Dict[str, Any]] = {
    "trial": {
        "id": "trial",
        "name": "7-Day Free Trial",
        "price_inr": 0,
        "price_display": "₹0",
        "duration_days": 7,
        "videos_limit": 1,
        "images_limit": 2,
        "free_edits_per_video": 1,
        "ad_credit_inr": 0,
        "ad_credit_leads_note": None,
        "badge": "7 Days Free",
        "highlight_note": "Try 1 AI Video + 2 AI Posters & post to Instagram free for 7 days",
        "bullets": [
            "1 AI Video Ad",
            "2 AI Posters / Images",
            "Direct Instagram Posting",
            "Valid for 7 days (upgrade on Day 8)",
        ],
        "features": {
            "ai_instagram_posts": True,
            "ai_banner_studio": False,
            "ai_script_studio": False,
            "all_templates": False,
            "custom_brand_theme": False,
            "max_video_duration_seconds": 8,
            "ai_insta_dm_replies": False,
            "ai_whatsapp_replies": False,
            "meta_ads": False,
            "brand_website": False,
            "custom_domain": False,
            "free_edits_per_video": 1,
            "ad_credit_inr": 0,
        },
    },
    "lite": {
        "id": "lite",
        "name": "Lite",
        "price_inr": 899,
        "price_display": "₹899",
        "duration_days": 28,
        "videos_limit": 4,
        "images_limit": 20,
        "free_edits_per_video": 2,
        "ad_credit_inr": 0,
        "ad_credit_leads_note": None,
        "badge": "Starter",
        "highlight_note": "Best for solo creators & local shops",
        "bullets": [
            "AI Instagram Posts",
            "20 AI Images",
            "4 AI Videos (2 free edits per video)",
        ],
        "features": {
            "ai_instagram_posts": True,
            "ai_banner_studio": True,
            "ai_script_studio": True,
            "all_templates": True,
            "custom_brand_theme": True,
            "max_video_duration_seconds": 16,
            "ai_insta_dm_replies": False,
            "ai_whatsapp_replies": False,
            "meta_ads": False,
            "brand_website": False,
            "custom_domain": False,
            "free_edits_per_video": 2,
            "ad_credit_inr": 0,
        },
    },
    "growth": {
        "id": "growth",
        "name": "Growth",
        "price_inr": 2100,
        "price_display": "₹2,100",
        "duration_days": 28,
        "videos_limit": 6,
        "images_limit": 78,
        "free_edits_per_video": 3,
        "ad_credit_inr": 0,
        "ad_credit_leads_note": None,
        "badge": "Popular",
        "highlight_note": "Auto Instagram DM replies & brand site",
        "bullets": [
            "AI Instagram Posts",
            "78 AI Images",
            "6 AI Videos (3 free edits per video)",
            "Website on your AdCraft address (yourbrand.adcraft.in)",
            "AI Replies on Insta DMs",
        ],
        "features": {
            "ai_instagram_posts": True,
            "ai_banner_studio": True,
            "ai_script_studio": True,
            "all_templates": True,
            "custom_brand_theme": True,
            "max_video_duration_seconds": 24,
            "ai_insta_dm_replies": True,
            "ai_whatsapp_replies": False,
            "meta_ads": False,
            "brand_website": True,
            "custom_domain": False,
            "free_edits_per_video": 3,
            "ad_credit_inr": 0,
        },
    },
    "scale": {
        "id": "scale",
        "name": "Scale",
        "price_inr": 6700,
        "price_display": "₹6,700",
        "duration_days": 28,
        "videos_limit": 8,
        "images_limit": 128,
        "free_edits_per_video": 3,
        "ad_credit_inr": 2000,
        "ad_credit_leads_note": "≈15–20 leads",
        "badge": "All-In-One",
        "highlight_note": "Meta Ads + WhatsApp AI + Custom Domain",
        "bullets": [
            "Everything in Growth",
            "128 AI Images",
            "8 AI Videos (3 free edits per video)",
            "Meta Ads",
            "AI Replies on WhatsApp",
            "Website on your own domain",
        ],
        "features": {
            "ai_instagram_posts": True,
            "ai_banner_studio": True,
            "ai_script_studio": True,
            "all_templates": True,
            "custom_brand_theme": True,
            "max_video_duration_seconds": 24,
            "ai_insta_dm_replies": True,
            "ai_whatsapp_replies": True,
            "meta_ads": True,
            "brand_website": True,
            "custom_domain": True,
            "free_edits_per_video": 3,
            "ad_credit_inr": 2000,
        },
    },
}

PAID_PLAN_ORDER: List[str] = ["lite", "growth", "scale"]


def _aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_inr(amount: int) -> str:
    return f"₹{amount:,}"


def get_paid_plans_catalog() -> List[PlanCatalogItemOut]:
    items: List[PlanCatalogItemOut] = []
    for pid in PAID_PLAN_ORDER:
        cfg = PLAN_CATALOG[pid]
        items.append(
            PlanCatalogItemOut(
                id=cfg["id"],
                name=cfg["name"],
                price_inr=cfg["price_inr"],
                price_display=cfg["price_display"],
                duration_days=cfg["duration_days"],
                videos_limit=cfg["videos_limit"],
                images_limit=cfg["images_limit"],
                free_edits_per_video=cfg["free_edits_per_video"],
                ad_credit_inr=cfg["ad_credit_inr"],
                ad_credit_leads_note=cfg["ad_credit_leads_note"],
                badge=cfg["badge"],
                highlight_note=cfg["highlight_note"],
                bullets=cfg["bullets"],
                features=PlanFeaturesOut(**cfg["features"]),
            )
        )
    return items


def get_or_create_subscription(db: Session, user: User) -> UserSubscription:
    """
    Ensures every user starts on a 7-Day Free Trial (1 Video + 2 Posters + Instagram Posting).
    Automatically transitions to `expired` on Day 8 if no paid plan has been purchased.
    """
    sub = (
        db.query(UserSubscription)
        .filter(UserSubscription.user_id == user.id)
        .first()
    )
    now = datetime.now(timezone.utc)

    if sub is None:
        trial_cfg = PLAN_CATALOG["trial"]
        # Anchor trial start to user's signup time (capped at now if clock drifted)
        base_start = _aware_utc(user.created_at) if user.created_at else now
        if base_start > now:
            base_start = now
        expires_at = base_start + timedelta(days=trial_cfg["duration_days"])
        initial_status = "expired" if now >= expires_at else "active"

        sub = UserSubscription(
            user_id=user.id,
            plan_id="trial",
            status=initial_status,
            started_at=base_start,
            expires_at=expires_at,
            videos_limit=trial_cfg["videos_limit"],
            videos_used=0,
            images_limit=trial_cfg["images_limit"],
            images_used=0,
            free_edits_per_video=trial_cfg["free_edits_per_video"],
            ad_credit_inr=0,
        )
        db.add(sub)
        db.commit()
        db.refresh(sub)
        return sub

    # Sync expiry status cleanly on every check
    exp = _aware_utc(sub.expires_at)
    if now >= exp and sub.status != "expired":
        sub.status = "expired"
        db.commit()
        db.refresh(sub)
    elif now < exp and sub.status == "expired":
        sub.status = "active"
        db.commit()
        db.refresh(sub)

    return sub


def build_subscription_status(db: Session, user: User) -> SubscriptionStatusResponse:
    sub = get_or_create_subscription(db, user)
    cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
    now = datetime.now(timezone.utc)
    started = _aware_utc(sub.started_at)
    expires = _aware_utc(sub.expires_at)

    elapsed_days = max(0.0, (now - started).total_seconds() / 86400.0)
    day_number = int(math.floor(elapsed_days)) + 1
    remaining_seconds = (expires - now).total_seconds()
    is_expired = remaining_seconds <= 0 or sub.status == "expired"
    days_remaining = 0 if is_expired else max(1, int(math.ceil(remaining_seconds / 86400.0)))

    videos_remaining = max(0, sub.videos_limit - sub.videos_used)
    images_remaining = max(0, sub.images_limit - sub.images_used)

    # Deduplicated daily Plan / Trial Expiring Soon notification trigger
    if is_expired or days_remaining <= 2:
        cutoff = now - timedelta(hours=24)
        recent_expiry_log = (
            db.query(NotificationLog)
            .filter(
                NotificationLog.user_id == user.id,
                NotificationLog.category == "plan_expiring",
                NotificationLog.created_at >= cutoff,
            )
            .first()
        )
        if recent_expiry_log is None:
            if is_expired:
                exp_title = (
                    "🔒 7-Day Free Trial Ended"
                    if cfg["id"] == "trial"
                    else f"🔒 {cfg['name']} Plan Expired"
                )
                exp_body = "Upgrade to Lite (₹899), Growth (₹2,100), or Scale (₹6,700) to unlock AI Videos, Posters & Auto-Pilot."
            else:
                day_txt = "1 day" if days_remaining == 1 else f"{days_remaining} days"
                exp_title = f"⏳ {cfg['name']} Expiring in {day_txt}"
                exp_body = f"Only {day_txt} left on your {cfg['name']}. Renew early to keep AI Auto-Pilot & Instagram posting uninterrupted."
            notify_user_async(
                user.id,
                category="plan_expiring",
                title=exp_title,
                body=exp_body,
                data={"screen": "Subscription", "plan_id": cfg["id"], "is_expired": is_expired},
                channel_id="adcraft_default",
            )

    payments_rows = (
        db.query(SubscriptionPayment)
        .filter(SubscriptionPayment.user_id == user.id)
        .order_by(SubscriptionPayment.created_at.desc())
        .limit(20)
        .all()
    )
    payments = [
        SubscriptionPaymentOut(
            id=p.id,
            plan_id=p.plan_id,
            plan_name=p.plan_name,
            amount_inr=p.amount_inr,
            amount_display=format_inr(p.amount_inr),
            duration_days=p.duration_days,
            invoice_code=p.invoice_code,
            status=p.status,
            created_at=p.created_at,
        )
        for p in payments_rows
    ]

    return SubscriptionStatusResponse(
        plan_id=cfg["id"],
        plan_name=cfg["name"],
        status="expired" if is_expired else "active",
        is_trial=(cfg["id"] == "trial"),
        is_expired=is_expired,
        requires_plan_upgrade=is_expired,
        day_number=day_number,
        duration_days=cfg["duration_days"],
        days_remaining=days_remaining,
        started_at=started,
        expires_at=expires,
        videos_limit=sub.videos_limit,
        videos_used=sub.videos_used,
        videos_remaining=videos_remaining,
        images_limit=sub.images_limit,
        images_used=sub.images_used,
        images_remaining=images_remaining,
        free_edits_per_video=sub.free_edits_per_video,
        ad_credit_inr=sub.ad_credit_inr,
        features=PlanFeaturesOut(**cfg["features"]),
        plans=get_paid_plans_catalog(),
        payments=payments,
    )


def assert_feature_access(
    db: Session,
    user: User,
    feature_key: str,
    upgrade_hint: str,
) -> UserSubscription:
    sub = get_or_create_subscription(db, user)
    now = datetime.now(timezone.utc)
    if now >= _aware_utc(sub.expires_at) or sub.status == "expired":
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Your 7-day free trial / plan has expired. Upgrade to continue.",
        )
    cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
    if not cfg["features"].get(feature_key, False):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=upgrade_hint,
        )
    return sub


def assert_can_generate(
    db: Session,
    user: User,
    kind: Literal["video", "image"],
    requested_duration_seconds: int = 8,
) -> UserSubscription:
    """
    Server-side enforcement of 7-day trial expiry, max video duration, & per-plan AI Video / AI Poster quotas.
    Raises HTTP 402 Payment Required with clear reason when expired, locked, or quota exhausted.
    """
    sub = get_or_create_subscription(db, user)
    now = datetime.now(timezone.utc)
    if now >= _aware_utc(sub.expires_at) or sub.status == "expired":
        if sub.plan_id == "trial":
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail="Your 7-day free trial has ended (Day 8). Choose Lite (₹899), Growth (₹2,100), or Scale (₹6,700) to continue creating AI ads.",
            )
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Your 28-day plan has expired. Renew or upgrade your plan to continue generating.",
        )

    cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])

    if kind == "video":
        max_dur = int(cfg["features"].get("max_video_duration_seconds", 8))
        if requested_duration_seconds > max_dur:
            req_plan = "Growth (₹2,100)" if requested_duration_seconds > 16 else "Lite (₹899)"
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"{requested_duration_seconds}s multi-scene videos require the {req_plan} plan (your {cfg['name']} supports up to {max_dur}s).",
            )
        if sub.videos_used >= sub.videos_limit:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"You have used all {sub.videos_limit} AI Video{'s' if sub.videos_limit != 1 else ''} included in your {cfg['name']}. Upgrade your plan to unlock more AI Videos!",
            )

    if kind == "image" and sub.images_used >= sub.images_limit:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=f"You have used all {sub.images_limit} AI Poster/Image{'s' if sub.images_limit != 1 else ''} included in your {cfg['name']}. Upgrade your plan to unlock up to 128 AI Images!",
        )

    return sub


def consume_quota(db: Session, user: User, kind: Literal["video", "image"]) -> None:
    sub = get_or_create_subscription(db, user)
    if kind == "video":
        sub.videos_used += 1
    else:
        sub.images_used += 1
    db.commit()


def refund_quota(db: Session, user_id: int, kind: Literal["video", "image"]) -> None:
    sub = (
        db.query(UserSubscription)
        .filter(UserSubscription.user_id == user_id)
        .first()
    )
    if sub is None:
        return
    if kind == "video" and sub.videos_used > 0:
        sub.videos_used -= 1
    elif kind == "image" and sub.images_used > 0:
        sub.images_used -= 1
    db.commit()


def activate_paid_plan(db: Session, user: User, plan_id: Literal["lite", "growth", "scale"]) -> SubscriptionStatusResponse:
    cfg = PLAN_CATALOG[plan_id]
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=cfg["duration_days"])

    sub = get_or_create_subscription(db, user)
    sub.plan_id = plan_id
    sub.status = "active"
    sub.started_at = now
    sub.expires_at = expires
    sub.videos_limit = cfg["videos_limit"]
    sub.videos_used = 0
    sub.images_limit = cfg["images_limit"]
    sub.images_used = 0
    sub.free_edits_per_video = cfg["free_edits_per_video"]
    sub.ad_credit_inr = cfg["ad_credit_inr"]

    invoice_code = f"INV-{now.strftime('%Y%m%d')}-{secrets.randbelow(9000) + 1000}"
    payment = SubscriptionPayment(
        user_id=user.id,
        plan_id=plan_id,
        plan_name=f"{cfg['name']} Plan ({cfg['duration_days']} days)",
        amount_inr=cfg["price_inr"],
        duration_days=cfg["duration_days"],
        invoice_code=invoice_code,
        status="Paid",
    )
    db.add(payment)
    db.commit()

    notify_user_async(
        user.id,
        category="plan_activated",
        title=f"🎉 {cfg['name']} Plan Activated!",
        body=f"Unlocked {cfg['images_limit']} AI Images & {cfg['videos_limit']} AI Videos for 28 days ({cfg['price_display']}).",
        data={"screen": "Home", "plan_id": plan_id},
        channel_id="adcraft_default",
    )

    return build_subscription_status(db, user)
