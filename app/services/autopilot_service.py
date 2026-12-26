"""
Autonomous AI Auto-Pilot Service:
- Builds a smart, plan-quota-matched queue of upcoming AI Videos, Posters, and Banners
  tailored to each user's BusinessProfile.
- Respects either Smart Auto Peak-Engagement Times (IST) OR user's Custom Date & Time.
- Executes due jobs automatically in the background: generates real AI media via Gemini,
  auto-publishes directly to the user's connected Instagram account via Meta Graph API,
  and sends live Firebase FCM Push Notifications + NotificationLog entries.
"""

import logging
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import SessionLocal
from app.models import (
    AutoPilotSettings,
    BusinessProfile,
    InstagramConnection,
    ScheduledAutoPost,
    User,
)
from app.schemas import (
    AutoPilotOverviewResponse,
    AutoPilotSettingsIn,
    BannerGenerateRequest,
    ScheduledAutoPostOut,
    VideoGenerateRequest,
)
from app.services.fcm_service import notify_user, notify_user_async
from app.services.gemini_service import (
    build_banner_prompt,
    build_video_prompt_and_script,
    generate_banner_bytes,
    poll_omni_video_job,
    save_omni_video_to_temp,
    start_omni_video_job,
)
from app.services.instagram_service import (
    convert_to_instagram_jpeg,
    publish_image_post,
    publish_reel_resumable,
)
from app.services.subscription_service import (
    PLAN_CATALOG,
    assert_can_generate,
    consume_quota,
    get_or_create_subscription,
    refund_quota,
)
from app.services.video_postprocess import postprocess_reel_with_ffmpeg

logger = logging.getLogger(__name__)
settings = get_settings()

IST_OFFSET = timedelta(hours=5, minutes=30)
IST_TZ = timezone(IST_OFFSET)

_SCHEDULER_STARTED = False
_SCHEDULER_LOCK = threading.Lock()
_EXECUTING_JOB_IDS = set()
_EXEC_LOCK = threading.Lock()

PEAK_HOURS_IST = [(11, 0), (18, 30), (20, 30)]  # 11:00 AM, 6:30 PM, 8:30 PM IST


def _aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_or_create_autopilot_settings(db: Session, user_id: int) -> AutoPilotSettings:
    row = (
        db.query(AutoPilotSettings)
        .filter(AutoPilotSettings.user_id == user_id)
        .first()
    )
    if row is None:
        tomorrow_ist = (datetime.now(IST_TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
        row = AutoPilotSettings(
            user_id=user_id,
            enabled=False,
            auto_video_enabled=True,
            auto_poster_enabled=True,
            auto_banner_enabled=False,
            auto_instagram_post=True,
            schedule_mode="auto",
            preferred_date=tomorrow_ist,
            preferred_time="19:00",
            repeat_cadence="smart",
            timezone_name="Asia/Kolkata",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _parse_custom_start_utc(preferred_date: str, preferred_time: str) -> datetime:
    now_ist = datetime.now(IST_TZ)
    hour, minute = 19, 0
    try:
        parts = (preferred_time or "19:00").strip().split(":")
        hour = max(0, min(23, int(parts[0])))
        minute = max(0, min(59, int(parts[1]))) if len(parts) > 1 else 0
    except ValueError:
        hour, minute = 19, 0

    target_date = now_ist.date()
    if preferred_date and len(preferred_date.strip()) >= 8:
        try:
            target_date = datetime.strptime(preferred_date.strip()[:10], "%Y-%m-%d").date()
        except ValueError:
            target_date = now_ist.date()

    candidate_ist = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        hour,
        minute,
        tzinfo=IST_TZ,
    )
    # If user picked a time that already passed today, move forward cleanly by 1 day
    if candidate_ist <= now_ist + timedelta(minutes=2):
        candidate_ist = candidate_ist + timedelta(days=1)
    return candidate_ist.astimezone(timezone.utc)


def _build_campaign_topics(profile: Optional[BusinessProfile]) -> List[Tuple[str, str]]:
    brand = profile.business_name if profile and profile.business_name else "Your Brand"
    industry = profile.industry_category if profile and profile.industry_category else "Business"
    tagline = profile.tagline if profile and profile.tagline else "Quality You Can Trust"
    return [
        (f"{brand} Signature Spotlight", f"{tagline} • Book / Visit Today"),
        (f"Weekend Special at {brand}", f"Exclusive {industry} Offer • Limited Slots"),
        (f"Why Smart Buyers Choose {brand}", f"Top-Rated {industry} Experience"),
        (f"Customer Favorite Drop", f"Trending Now at {brand} • DM to Claim"),
        (f"Behind the Craft — {brand}", f"Premium {industry} Excellence"),
        (f"Flash Value Offer", f"Don't Miss This Week's Deal at {brand}"),
    ]


def rebuild_autopilot_schedule(db: Session, user: User, cfg_row: AutoPilotSettings) -> List[ScheduledAutoPost]:
    """
    Rebuilds pending future 'scheduled' slots cleanly based on the user's active plan quotas
    (videos_remaining & images_remaining) and selected schedule_mode (auto vs custom).
    Preserves all historical posted/failed/generating records.
    """
    db.query(ScheduledAutoPost).filter(
        ScheduledAutoPost.user_id == user.id,
        ScheduledAutoPost.status == "scheduled",
    ).delete()
    db.commit()

    if not cfg_row.enabled:
        return []

    sub = get_or_create_subscription(db, user)
    if sub.status == "expired":
        return []

    plan_cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
    banner_allowed = bool(plan_cfg["features"].get("ai_banner_studio", False))

    videos_rem = max(0, sub.videos_limit - sub.videos_used)
    images_rem = max(0, sub.images_limit - sub.images_used)

    # Cap visible upcoming auto-queue neatly to at most 8 upcoming items (auto-replenishes as plan runs)
    planned_types: List[Tuple[str, str]] = []
    v_budget = min(videos_rem, 4) if cfg_row.auto_video_enabled else 0
    want_posters = cfg_row.auto_poster_enabled
    want_banners = cfg_row.auto_banner_enabled and banner_allowed
    img_budget = min(images_rem, 6) if (want_posters or want_banners) else 0

    # Interleave videos, posters, and banners naturally for a balanced Instagram feed!
    toggle_banner = False
    while (v_budget > 0 or img_budget > 0) and len(planned_types) < 8:
        if v_budget > 0:
            planned_types.append(("video", "9:16"))
            v_budget -= 1
        if img_budget > 0 and len(planned_types) < 8:
            if want_posters and want_banners:
                planned_types.append(("banner", "16:9") if toggle_banner else ("poster", "9:16"))
                toggle_banner = not toggle_banner
            elif want_banners:
                planned_types.append(("banner", "16:9"))
            else:
                planned_types.append(("poster", "9:16"))
            img_budget -= 1

    if not planned_types:
        return []

    profile = db.query(BusinessProfile).filter(BusinessProfile.user_id == user.id).first()
    topics = _build_campaign_topics(profile)
    brand = profile.business_name if profile else "Our Brand"

    now_ist = datetime.now(IST_TZ)
    created_jobs: List[ScheduledAutoPost] = []

    if cfg_row.schedule_mode == "custom":
        base_utc = _parse_custom_start_utc(cfg_row.preferred_date, cfg_row.preferred_time)
        step_days = 1
        if cfg_row.repeat_cadence == "alternate_days":
            step_days = 2
        elif cfg_row.repeat_cadence == "weekly":
            step_days = 7
        elif cfg_row.repeat_cadence == "smart":
            step_days = 2

        for idx, (mtype, ratio) in enumerate(planned_types):
            title, offer = topics[idx % len(topics)]
            sched_utc = base_utc + timedelta(days=idx * step_days)
            job = ScheduledAutoPost(
                user_id=user.id,
                media_type=mtype,
                aspect_ratio=ratio,
                campaign_title=title,
                offer_text=offer,
                caption=f"{title} — {offer}\n\n#AdCraftAI #{brand.replace(' ', '')} #ReelsIndia",
                scheduled_for=sched_utc,
                status="scheduled",
            )
            db.add(job)
            created_jobs.append(job)
    else:
        # Smart Auto-Selection: evenly spread across plan validity at peak IST engagement hours
        days_left = max(1, int((_aware_utc(sub.expires_at) - datetime.now(timezone.utc)).total_seconds() // 86400))
        spacing_days = max(1, min(4, days_left // max(1, len(planned_types))))
        start_day = (now_ist + timedelta(days=1)).date()

        for idx, (mtype, ratio) in enumerate(planned_types):
            title, offer = topics[idx % len(topics)]
            slot_date = start_day + timedelta(days=idx * spacing_days)
            peak_h, peak_m = PEAK_HOURS_IST[idx % len(PEAK_HOURS_IST)]
            sched_ist = datetime(
                slot_date.year, slot_date.month, slot_date.day, peak_h, peak_m, tzinfo=IST_TZ
            )
            job = ScheduledAutoPost(
                user_id=user.id,
                media_type=mtype,
                aspect_ratio=ratio,
                campaign_title=title,
                offer_text=offer,
                caption=f"{title} — {offer}\n\n#AdCraftAI #{brand.replace(' ', '')} #ReelsIndia",
                scheduled_for=sched_ist.astimezone(timezone.utc),
                status="scheduled",
            )
            db.add(job)
            created_jobs.append(job)

    db.commit()
    for j in created_jobs:
        db.refresh(j)
    return created_jobs


def build_autopilot_overview(
    db: Session,
    user: User,
    message: Optional[str] = None,
) -> AutoPilotOverviewResponse:
    cfg_row = get_or_create_autopilot_settings(db, user.id)
    sub = get_or_create_subscription(db, user)
    ig_conn = (
        db.query(InstagramConnection)
        .filter(InstagramConnection.user_id == user.id)
        .first()
    )
    ig_connected = bool(
        (ig_conn and ig_conn.ig_user_id and ig_conn.access_token)
        or (settings.INSTAGRAM_ACCOUNT_ID.strip() and settings.INSTAGRAM_ACCESS_TOKEN.strip())
    )
    ig_username = (
        ig_conn.username
        if ig_conn and ig_conn.username
        else ("env-account" if ig_connected else None)
    )

    jobs = (
        db.query(ScheduledAutoPost)
        .filter(
            ScheduledAutoPost.user_id == user.id,
            ScheduledAutoPost.status != "cancelled",
        )
        .order_by(ScheduledAutoPost.scheduled_for.asc())
        .limit(20)
        .all()
    )

    plan_name = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])["name"]
    return AutoPilotOverviewResponse(
        settings=AutoPilotSettingsIn(
            enabled=bool(cfg_row.enabled),
            auto_video_enabled=bool(cfg_row.auto_video_enabled),
            auto_poster_enabled=bool(cfg_row.auto_poster_enabled),
            auto_banner_enabled=bool(cfg_row.auto_banner_enabled),
            auto_instagram_post=bool(cfg_row.auto_instagram_post),
            schedule_mode="custom" if cfg_row.schedule_mode == "custom" else "auto",
            preferred_date=cfg_row.preferred_date or "",
            preferred_time=cfg_row.preferred_time or "19:00",
            repeat_cadence=cfg_row.repeat_cadence
            if cfg_row.repeat_cadence in ("smart", "daily", "alternate_days", "weekly")
            else "smart",
            timezone_name=cfg_row.timezone_name or "Asia/Kolkata",
        ),
        instagram_connected=ig_connected,
        instagram_username=ig_username,
        plan_name=plan_name,
        videos_remaining=max(0, sub.videos_limit - sub.videos_used),
        images_remaining=max(0, sub.images_limit - sub.images_used),
        schedule=[
            ScheduledAutoPostOut(
                id=j.id,
                media_type=j.media_type,
                aspect_ratio=j.aspect_ratio,
                campaign_title=j.campaign_title,
                offer_text=j.offer_text,
                scheduled_for=j.scheduled_for,
                status=j.status,
                instagram_media_id=j.instagram_media_id,
                instagram_permalink=j.instagram_permalink,
                error_message=j.error_message,
                executed_at=j.executed_at,
            )
            for j in jobs
        ],
        message=message,
    )


def execute_autopilot_job_by_id(job_id: int) -> None:
    """
    Executes a single ScheduledAutoPost end-to-end:
    Generates real AI Video / Poster / Banner from user's BusinessProfile, consumes quota,
    auto-publishes to Instagram if enabled & connected, and fires FCM Push + NotificationLog.
    """
    with _EXEC_LOCK:
        if job_id in _EXECUTING_JOB_IDS:
            return
        _EXECUTING_JOB_IDS.add(job_id)

    db = SessionLocal()
    temp_files: List[Path] = []
    quota_consumed_kind: Optional[str] = None
    try:
        job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
        if job is None or job.status not in ("scheduled", "failed"):
            return

        user = db.query(User).filter(User.id == job.user_id).first()
        if user is None:
            return

        cfg_row = get_or_create_autopilot_settings(db, user.id)
        profile = db.query(BusinessProfile).filter(BusinessProfile.user_id == user.id).first()
        lang = (
            profile.default_language
            if profile and profile.default_language in ("Hindi", "Hinglish", "English")
            else "English"
        )

        kind = "video" if job.media_type == "video" else "image"
        try:
            assert_can_generate(db, user, kind, requested_duration_seconds=8)
        except Exception as quota_exc:
            job.status = "failed"
            job.error_message = str(getattr(quota_exc, "detail", quota_exc))
            job.executed_at = datetime.now(timezone.utc)
            db.commit()
            notify_user(
                db,
                user.id,
                category="autopilot_failed",
                title="⚠️ Auto-Pilot Paused (Plan Quota)",
                body=job.error_message[:200],
                data={"screen": "Profile", "job_id": job.id},
                channel_id="adcraft_default",
            )
            return

        job.status = "generating"
        job.error_message = None
        db.commit()

        ig_conn = (
            db.query(InstagramConnection)
            .filter(InstagramConnection.user_id == user.id)
            .first()
        )
        ig_user_id = (
            ig_conn.ig_user_id
            if ig_conn and ig_conn.ig_user_id and ig_conn.access_token
            else settings.INSTAGRAM_ACCOUNT_ID.strip() or None
        )
        ig_token = (
            ig_conn.access_token
            if ig_conn and ig_conn.ig_user_id and ig_conn.access_token
            else settings.INSTAGRAM_ACCESS_TOKEN.strip() or None
        )
        ig_handle = f"@{ig_conn.username}" if ig_conn and ig_conn.username else "Instagram"

        token_hex = uuid.uuid4().hex
        if job.media_type == "video":
            vid_req = VideoGenerateRequest(
                campaign_title=job.campaign_title,
                offer_text=job.offer_text or job.campaign_title,
                language=lang,
                aspect_ratio="9:16",
                duration_seconds=8,
                generate_audio=True,
                custom_instructions="Auto-Pilot high-converting commercial Reel tailored to business.",
            )
            visual_prompt, _ = build_video_prompt_and_script(profile, vid_req)
            inter_id, _ = start_omni_video_job(
                visual_prompt=visual_prompt,
                aspect_ratio="9:16",
                duration_seconds=8,
                resolution=settings.VEO_RESOLUTION,
            )
            consume_quota(db, user, "video")
            quota_consumed_kind = "video"

            # Poll Gemini Omni up to 5 minutes
            deadline = time.time() + 300
            raw_mp4 = settings.TEMP_IG_DIR / f"ap_{token_hex}.mp4"
            temp_files.append(raw_mp4)
            completed = False
            while time.time() < deadline:
                time.sleep(8)
                inter = poll_omni_video_job(inter_id)
                st = getattr(inter, "status", "in_progress")
                if st == "completed":
                    save_omni_video_to_temp(inter, str(raw_mp4))
                    completed = True
                    break
                if st not in ("in_progress", "requires_action"):
                    raise RuntimeError(f"Auto-Pilot video render failed with status: {st}")

            if not completed:
                raise TimeoutError("Auto-Pilot video render timed out.")

            logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
            postprocess_reel_with_ffmpeg(
                clip_paths=[raw_mp4],
                output_path=raw_mp4,
                logo_path=logo_path if logo_path and logo_path.exists() else None,
                headline_text=job.campaign_title,
                cta_text=job.offer_text,
            )

            if cfg_row.auto_instagram_post and ig_user_id and ig_token:
                media_id, permalink = publish_reel_resumable(
                    ig_user_id=ig_user_id,
                    access_token=ig_token,
                    video_path=raw_mp4,
                    caption=job.caption,
                    share_to_feed=True,
                )
                job.status = "posted"
                job.instagram_media_id = media_id
                job.instagram_permalink = permalink
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="autopilot_posted",
                    title="🤖 Auto-Pilot Reel Posted on Instagram!",
                    body=f"'{job.campaign_title}' was auto-generated & published live on {ig_handle}.",
                    data={"screen": "MyCreations", "permalink": permalink or ""},
                    channel_id="social_publish",
                )
            else:
                job.status = "generated_only"
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="video_ready",
                    title="🤖 Auto-Pilot Video Generated!",
                    body=f"'{job.campaign_title}' was auto-created. Connect Instagram in Profile for auto-posting.",
                    data={"screen": "Profile"},
                    channel_id="video_renders",
                )
        else:
            # Auto Poster or Banner
            banner_req = BannerGenerateRequest(
                campaign_title=job.campaign_title,
                offer_text=job.offer_text or job.campaign_title,
                language=lang,
                aspect_ratio=job.aspect_ratio if job.aspect_ratio in ("9:16", "1:1", "16:9", "4:5") else "9:16",
                custom_instructions=f"Auto-Pilot luxury promotional {job.media_type} tailored to business.",
            )
            prompt = build_banner_prompt(profile, banner_req)
            img_bytes, _ = generate_banner_bytes(prompt=prompt, aspect_ratio=banner_req.aspect_ratio)
            consume_quota(db, user, "image")
            quota_consumed_kind = "image"

            raw_png = settings.TEMP_IG_DIR / f"ap_{token_hex}.png"
            jpg_path = settings.TEMP_IG_DIR / f"ap_{token_hex}.jpg"
            temp_files.extend([raw_png, jpg_path])
            raw_png.write_bytes(img_bytes)

            if cfg_row.auto_instagram_post and ig_user_id and ig_token:
                convert_to_instagram_jpeg(raw_png, jpg_path)
                pub_base = settings.PUBLIC_BASE_URL.strip().rstrip("/")
                public_temp_url = (
                    f"{pub_base}{settings.API_V1_PREFIX}/instagram/temp/{jpg_path.name}"
                    if pub_base.startswith("https://")
                    else None
                )
                placement = "STORIES" if job.aspect_ratio == "9:16" else "FEED"
                media_id, permalink = publish_image_post(
                    ig_user_id=ig_user_id,
                    access_token=ig_token,
                    jpg_path=jpg_path,
                    caption=job.caption,
                    placement=placement,
                    public_temp_url=public_temp_url,
                )
                job.status = "posted"
                job.instagram_media_id = media_id
                job.instagram_permalink = permalink
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="autopilot_posted",
                    title=f"🤖 Auto-Pilot {job.media_type.title()} Live on Instagram!",
                    body=f"'{job.campaign_title}' was auto-designed & posted to {ig_handle} ({placement}).",
                    data={"screen": "MyCreations", "permalink": permalink or ""},
                    channel_id="social_publish",
                )
            else:
                job.status = "generated_only"
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="poster_ready",
                    title=f"🤖 Auto-Pilot {job.media_type.title()} Created!",
                    body=f"'{job.campaign_title}' was auto-generated. Connect Instagram in Profile to enable auto-posting.",
                    data={"screen": "Profile"},
                    channel_id="adcraft_default",
                )

    except Exception as exc:
        logger.exception("[AutoPilot] Job %s failed", job_id)
        try:
            job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
            if job is not None:
                if quota_consumed_kind:
                    refund_quota(db, job.user_id, quota_consumed_kind)  # type: ignore[arg-type]
                job.status = "failed"
                job.error_message = str(exc)[:300]
                job.executed_at = datetime.now(timezone.utc)
                db.commit()
                notify_user(
                    db,
                    job.user_id,
                    category="autopilot_failed",
                    title="⚠️ Auto-Pilot Run Failed",
                    body=f"Could not complete '{job.campaign_title}': {str(exc)[:140]}",
                    data={"screen": "Profile", "job_id": job.id},
                    channel_id="adcraft_default",
                )
        except Exception:
            pass
    finally:
        for f in temp_files:
            f.unlink(missing_ok=True)
        db.close()
        with _EXEC_LOCK:
            _EXECUTING_JOB_IDS.discard(job_id)


def process_due_autopilot_jobs() -> int:
    """
    Finds all ScheduledAutoPost rows whose scheduled_for <= now (UTC) for users with
    Auto-Pilot enabled, and dispatches each on a background worker thread.
    """
    db = SessionLocal()
    dispatched = 0
    try:
        now = datetime.now(timezone.utc)
        due_rows = (
            db.query(ScheduledAutoPost)
            .join(AutoPilotSettings, AutoPilotSettings.user_id == ScheduledAutoPost.user_id)
            .filter(
                AutoPilotSettings.enabled.is_(True),
                ScheduledAutoPost.status == "scheduled",
                ScheduledAutoPost.scheduled_for <= now,
            )
            .order_by(ScheduledAutoPost.scheduled_for.asc())
            .limit(5)
            .all()
        )
        for row in due_rows:
            threading.Thread(
                target=execute_autopilot_job_by_id,
                args=(row.id,),
                daemon=True,
            ).start()
            dispatched += 1
    except Exception:
        logger.exception("[AutoPilot] Error scanning due jobs")
    finally:
        db.close()
    return dispatched


def start_autopilot_background_scheduler() -> None:
    """
    Lightweight background daemon checking for due Auto-Pilot posts every 60 seconds.
    Safe across reloads & zero external Celery/Redis infrastructure required!
    """
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return
        _SCHEDULER_STARTED = True

    def _loop() -> None:
        logger.info("[AutoPilot] Background scheduler thread started (60s interval).")
        while True:
            time.sleep(60)
            process_due_autopilot_jobs()

    threading.Thread(target=_loop, daemon=True, name="autopilot-scheduler").start()
