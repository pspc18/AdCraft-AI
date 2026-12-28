"""
Autonomous Just-In-Time AI Auto-Pilot Service:
- Never pre-creates future tasks when settings are saved! Instead, stores the user's
  separate Video & Image schedule rules (`video_next_run_at`, `image_next_run_at`).
- Every 60s (or via `/api/autopilot/cron-tick`), checks due users and creates + executes
  the AI Video / Poster / Banner job ON TIME tailored to the client's BusinessProfile
  (business type, brand name, offer, language, colors & brand logo).
- Persists finished Auto-Pilot media + video frame thumbnail so it shows live on the
  client's Home Dashboard, auto-posts to Instagram per each media type's toggle, and
  fires a Firebase FCM Push Notification + Workflow NotificationLog!
"""

import logging
import re
import subprocess
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlparse

from sqlalchemy import or_, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import SessionLocal, engine
from app.models import (
    AutoPilotSettings,
    BusinessProfile,
    InstagramConnection,
    NotificationLog,
    ScheduledAutoPost,
    User,
)
from app.schemas import (
    AdScriptGenerateRequest,
    AutoPilotOverviewResponse,
    AutoPilotSettingsIn,
    BannerGenerateRequest,
    ScheduledAutoPostOut,
    UpcomingAutoPilotSlotOut,
    VideoGenerateRequest,
)
from app.services.fcm_service import notify_user
from app.services.creative_diversity_service import pick_fresh_creative_dna
from app.services.gemini_service import (
    build_banner_prompt_with_dna,
    build_video_prompt_and_script,
    download_veo_video_to_temp,
    generate_ad_script,
    generate_banner_bytes,
    generate_fresh_autopilot_concept,
    poll_omni_video_job,
    poll_veo_video_operation,
    save_omni_video_to_temp,
    start_omni_video_job,
    start_veo_video_job,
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
from app.services.video_postprocess import _resolve_ffmpeg_exe, postprocess_reel_with_ffmpeg

logger = logging.getLogger(__name__)
settings = get_settings()

IST_OFFSET = timedelta(hours=5, minutes=30)
IST_TZ = timezone(IST_OFFSET)

_SCHEDULER_STARTED = False
_SCHEDULER_LOCK = threading.Lock()
_EXECUTING_JOB_IDS = set()
_EXEC_LOCK = threading.Lock()
_QUEUE_WAKE_EVENT = threading.Event()
_LAST_SCHEDULER_HEARTBEAT: Optional[datetime] = None

RETRY_BACKOFF_SECONDS = [60, 180, 600]  # 1m -> 3m -> 10m automatic retries
STALE_GENERATING_MINUTES = 15


def get_scheduler_health() -> dict:
    now = datetime.now(timezone.utc)
    hb = _LAST_SCHEDULER_HEARTBEAT
    alive = bool(_SCHEDULER_STARTED and hb is not None and (now - hb).total_seconds() < 90)
    return {
        "scheduler_started": _SCHEDULER_STARTED,
        "scheduler_alive": alive,
        "last_heartbeat_ist": format_ist_label(hb) if hb else "Starting...",
        "server_time_ist": format_ist_label(now),
    }

PEAK_HOURS_VIDEO_IST = [(19, 0), (20, 30), (18, 0)]  # 07:00 PM, 08:30 PM, 06:00 PM IST
PEAK_HOURS_IMAGE_IST = [(11, 30), (13, 0), (17, 30)]  # 11:30 AM, 01:00 PM, 05:30 PM IST


def ensure_autopilot_columns() -> None:
    """
    Safely adds new Auto-Pilot columns on existing SQLite DBs without wiping user data.
    """
    settings_cols = {
        "video_schedule_mode": "VARCHAR(20) NOT NULL DEFAULT 'auto'",
        "video_preferred_date": "VARCHAR(20) NOT NULL DEFAULT ''",
        "video_preferred_time": "VARCHAR(16) NOT NULL DEFAULT '07:00 PM'",
        "video_repeat_cadence": "VARCHAR(20) NOT NULL DEFAULT 'every_2_days'",
        "video_auto_instagram_post": "BOOLEAN NOT NULL DEFAULT 1",
        "image_schedule_mode": "VARCHAR(20) NOT NULL DEFAULT 'auto'",
        "image_preferred_date": "VARCHAR(20) NOT NULL DEFAULT ''",
        "image_preferred_time": "VARCHAR(16) NOT NULL DEFAULT '11:30 AM'",
        "image_repeat_cadence": "VARCHAR(20) NOT NULL DEFAULT 'daily'",
        "image_auto_instagram_post": "BOOLEAN NOT NULL DEFAULT 1",
        "video_next_run_at": "DATETIME NULL",
        "image_next_run_at": "DATETIME NULL",
        "video_run_index": "INTEGER NOT NULL DEFAULT 0",
        "image_run_index": "INTEGER NOT NULL DEFAULT 0",
    }
    post_cols = {
        "media_path": "VARCHAR(400) NULL",
        "thumbnail_path": "VARCHAR(400) NULL",
        "retry_count": "INTEGER NOT NULL DEFAULT 0",
        "max_retries": "INTEGER NOT NULL DEFAULT 3",
        "next_retry_at": "DATETIME NULL",
        "started_at": "DATETIME NULL",
    }
    user_cols = {
        "is_active": "BOOLEAN NOT NULL DEFAULT 1",
    }
    business_cols = {
        "business_description": "TEXT NOT NULL DEFAULT ''",
        "products_services": "TEXT NOT NULL DEFAULT ''",
        "usp_highlights": "TEXT NOT NULL DEFAULT ''",
        "customer_pain_points": "TEXT NOT NULL DEFAULT ''",
        "price_or_offer_range": "VARCHAR(240) NOT NULL DEFAULT ''",
        "service_area": "VARCHAR(140) NOT NULL DEFAULT ''",
        "preferred_cta": "VARCHAR(120) NOT NULL DEFAULT ''",
        "trust_proof": "VARCHAR(260) NOT NULL DEFAULT ''",
    }
    try:
        with engine.begin() as conn:
            for tbl, needed in (
                ("users", user_cols),
                ("business_profiles", business_cols),
                ("autopilot_settings", settings_cols),
                ("scheduled_autoposts", post_cols),
            ):
                cols = {
                    row[1]
                    for row in conn.execute(text(f"PRAGMA table_info({tbl})")).fetchall()
                }
                if not cols:
                    continue
                for col_name, col_ddl in needed.items():
                    if col_name not in cols:
                        conn.execute(
                            text(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {col_ddl}")
                        )
                        logger.info("[AutoPilot] Migrated column %s.%s", tbl, col_name)
    except Exception:
        logger.exception("[AutoPilot] Column migration check failed")


def _aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_date_dmy(d: date) -> str:
    return d.strftime("%d-%m-%Y")


def format_ist_label(dt: datetime) -> str:
    ist_dt = _aware_utc(dt).astimezone(IST_TZ)
    return ist_dt.strftime("%d-%m-%Y • %I:%M %p IST")


def parse_date_flexible(raw: str) -> Optional[date]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(cleaned[:10], fmt).date()
        except ValueError:
            continue
    return None


def normalize_date_dmy(raw: str, fallback_days: int = 1) -> str:
    parsed = parse_date_flexible(raw)
    if parsed is not None:
        return format_date_dmy(parsed)
    return format_date_dmy((datetime.now(IST_TZ) + timedelta(days=fallback_days)).date())


def parse_time_flexible(raw: str, default_hour: int = 19, default_min: int = 0) -> Tuple[int, int]:
    cleaned = (raw or "").strip().upper()
    if not cleaned:
        return default_hour, default_min

    m12 = re.match(r"^(\d{1,2}):(\d{2})\s*(AM|PM)$", cleaned)
    if m12:
        h = max(1, min(12, int(m12.group(1))))
        m = max(0, min(59, int(m12.group(2))))
        mer = m12.group(3)
        if mer == "AM":
            h24 = 0 if h == 12 else h
        else:
            h24 = 12 if h == 12 else h + 12
        return h24, m

    m24 = re.match(r"^(\d{1,2}):(\d{2})$", cleaned)
    if m24:
        return max(0, min(23, int(m24.group(1)))), max(0, min(59, int(m24.group(2))))

    return default_hour, default_min


def normalize_time_12h(raw: str, default_hour: int = 19, default_min: int = 0) -> str:
    h24, m = parse_time_flexible(raw, default_hour=default_hour, default_min=default_min)
    mer = "AM" if h24 < 12 else "PM"
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    return f"{h12:02d}:{m:02d} {mer}"


def _cadence_step_days(cadence: str) -> int:
    if cadence == "daily":
        return 1
    if cadence in ("every_2_days", "alternate_days", "smart"):
        return 2
    if cadence == "every_3_days":
        return 3
    if cadence == "weekly":
        return 7
    return 2


def get_or_create_autopilot_settings(db: Session, user_id: int) -> AutoPilotSettings:
    row = (
        db.query(AutoPilotSettings)
        .filter(AutoPilotSettings.user_id == user_id)
        .first()
    )
    if row is None:
        tomorrow_dmy = format_date_dmy((datetime.now(IST_TZ) + timedelta(days=1)).date())
        row = AutoPilotSettings(
            user_id=user_id,
            enabled=False,
            auto_video_enabled=True,
            auto_poster_enabled=True,
            auto_banner_enabled=False,
            auto_instagram_post=True,
            schedule_mode="auto",
            preferred_date=tomorrow_dmy,
            preferred_time="07:00 PM",
            repeat_cadence="every_2_days",
            video_schedule_mode="auto",
            video_preferred_date=tomorrow_dmy,
            video_preferred_time="07:00 PM",
            video_repeat_cadence="every_2_days",
            video_auto_instagram_post=True,
            image_schedule_mode="auto",
            image_preferred_date=tomorrow_dmy,
            image_preferred_time="11:30 AM",
            image_repeat_cadence="daily",
            image_auto_instagram_post=True,
            video_next_run_at=None,
            image_next_run_at=None,
            video_run_index=0,
            image_run_index=0,
            timezone_name="Asia/Kolkata",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _compute_next_slot_utc(
    *,
    mode: str,
    preferred_date: str,
    preferred_time: str,
    cadence: str,
    run_index: int,
    default_hour: int,
    default_min: int,
    peak_slots: List[Tuple[int, int]],
    advance_from_now: bool = False,
) -> datetime:
    now_ist = datetime.now(IST_TZ)
    step_days = _cadence_step_days(cadence)

    if mode == "custom":
        hour, minute = parse_time_flexible(preferred_time, default_hour=default_hour, default_min=default_min)
        if advance_from_now:
            next_date = (now_ist + timedelta(days=step_days)).date()
            return datetime(
                next_date.year, next_date.month, next_date.day, hour, minute, tzinfo=IST_TZ
            ).astimezone(timezone.utc)

        target_date = parse_date_flexible(preferred_date) or (now_ist + timedelta(days=1)).date()
        candidate_ist = datetime(
            target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=IST_TZ
        )
        # Only push to the next cadence slot if the chosen date/time is strictly in the past (> 60s ago).
        # If user picks a time just seconds ahead (or within the current minute), honor it TODAY!
        while candidate_ist < now_ist - timedelta(seconds=60):
            candidate_ist = candidate_ist + timedelta(days=step_days)
        return candidate_ist.astimezone(timezone.utc)

    # Smart Auto Peak IST selection
    ph, pm = peak_slots[run_index % len(peak_slots)]
    if advance_from_now:
        next_date = (now_ist + timedelta(days=step_days)).date()
        return datetime(
            next_date.year, next_date.month, next_date.day, ph, pm, tzinfo=IST_TZ
        ).astimezone(timezone.utc)

    # Try today's peak slot if still at least 15 minutes ahead, otherwise tomorrow
    today_candidate = datetime(
        now_ist.year, now_ist.month, now_ist.day, ph, pm, tzinfo=IST_TZ
    )
    if today_candidate > now_ist + timedelta(minutes=15):
        return today_candidate.astimezone(timezone.utc)
    tomorrow = (now_ist + timedelta(days=1)).date()
    return datetime(
        tomorrow.year, tomorrow.month, tomorrow.day, ph, pm, tzinfo=IST_TZ
    ).astimezone(timezone.utc)


def sync_autopilot_next_runs(db: Session, user: User, cfg_row: AutoPilotSettings) -> None:
    """
    Updates just-in-time `video_next_run_at` & `image_next_run_at` based on the saved settings.
    NEVER pre-creates future ScheduledAutoPost rows — also cleans up any old legacy 'scheduled' rows!
    """
    db.query(ScheduledAutoPost).filter(
        ScheduledAutoPost.user_id == user.id,
        ScheduledAutoPost.status == "scheduled",
    ).delete()

    if not cfg_row.enabled:
        cfg_row.video_next_run_at = None
        cfg_row.image_next_run_at = None
        db.commit()
        db.refresh(cfg_row)
        return

    sub = get_or_create_subscription(db, user)
    now_utc = datetime.now(timezone.utc)
    plan_expired = sub.status == "expired" or _aware_utc(sub.expires_at) <= now_utc
    if plan_expired:
        cfg_row.video_next_run_at = None
        cfg_row.image_next_run_at = None
        db.commit()
        db.refresh(cfg_row)
        return

    plan_cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
    banner_allowed = bool(plan_cfg["features"].get("ai_banner_studio", False))

    if cfg_row.auto_video_enabled and (sub.videos_limit - sub.videos_used) > 0:
        cfg_row.video_next_run_at = _compute_next_slot_utc(
            mode=cfg_row.video_schedule_mode,
            preferred_date=cfg_row.video_preferred_date,
            preferred_time=cfg_row.video_preferred_time,
            cadence=cfg_row.video_repeat_cadence,
            run_index=cfg_row.video_run_index or 0,
            default_hour=19,
            default_min=0,
            peak_slots=PEAK_HOURS_VIDEO_IST,
            advance_from_now=False,
        )
    else:
        cfg_row.video_next_run_at = None

    want_images = bool(cfg_row.auto_poster_enabled) or (bool(cfg_row.auto_banner_enabled) and banner_allowed)
    if want_images and (sub.images_limit - sub.images_used) > 0:
        cfg_row.image_next_run_at = _compute_next_slot_utc(
            mode=cfg_row.image_schedule_mode,
            preferred_date=cfg_row.image_preferred_date,
            preferred_time=cfg_row.image_preferred_time,
            cadence=cfg_row.image_repeat_cadence,
            run_index=cfg_row.image_run_index or 0,
            default_hour=11,
            default_min=30,
            peak_slots=PEAK_HOURS_IMAGE_IST,
            advance_from_now=False,
        )
    else:
        cfg_row.image_next_run_at = None

    db.commit()
    db.refresh(cfg_row)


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


def _resolve_public_https_base() -> str:
    pub = (settings.PUBLIC_BASE_URL or "").strip().rstrip("/")
    if pub.startswith("https://"):
        return pub
    redir = (settings.META_REDIRECT_URI or "").strip()
    if redir.startswith("https://"):
        parsed = urlparse(redir)
        if parsed.scheme == "https" and parsed.netloc:
            return f"https://{parsed.netloc}"
    return ""


def _render_linked_24s_clips(
    scene_prompts: List[str],
    clip_paths: List[Path],
    job: ScheduledAutoPost,
    db: Session,
) -> None:
    """
    Renders 3 linked 8-second vertical 9:16 commercial scenes (24s total) in parallel
    using Google Veo 3.1 Fast (with Omni fallback if Veo fails to launch), polling all 3
    cleanly with live progress updates until all 3 MP4 clips are downloaded on disk!
    """
    tasks = []
    for idx, prompt in enumerate(scene_prompts):
        if idx > 0:
            time.sleep(0.5)
        try:
            op, mdl = start_veo_video_job(
                visual_prompt=prompt,
                duration_seconds=8,
                generate_audio=True,
            )
            tasks.append({"idx": idx, "provider": "veo", "op": op, "model": mdl, "done": False, "path": clip_paths[idx]})
        except Exception as veo_exc:
            logger.warning("[AutoPilot] Veo launch failed for scene %d (%s); falling back to Omni.", idx + 1, veo_exc)
            inter_id, mdl = start_omni_video_job(
                visual_prompt=prompt,
                aspect_ratio="9:16",
                duration_seconds=8,
                resolution=settings.VEO_RESOLUTION,
            )
            tasks.append({"idx": idx, "provider": "omni", "op": inter_id, "model": mdl, "done": False, "path": clip_paths[idx]})

    start_ts = time.time()
    deadline = start_ts + 420  # 7 min max across all 3 parallel 8s clips
    total = len(tasks)
    job.error_message = f"Step 2/4: Rendering 24s Video (0/{total} scenes ready)..."
    db.commit()

    while time.time() < deadline:
        time.sleep(8)
        done_count = 0
        for t in tasks:
            if t["done"]:
                done_count += 1
                continue
            if t["provider"] == "veo":
                t["op"] = poll_veo_video_operation(t["op"])
                if getattr(t["op"], "done", False):
                    if getattr(t["op"], "error", None):
                        raise RuntimeError(f"Scene {t['idx'] + 1} ({t['model']}) error: {t['op'].error}")
                    download_veo_video_to_temp(t["op"], str(t["path"]))
                    t["done"] = True
                    done_count += 1
            else:
                inter = poll_omni_video_job(str(t["op"]))
                st = getattr(inter, "status", "in_progress")
                if st == "completed":
                    save_omni_video_to_temp(inter, str(t["path"]))
                    t["done"] = True
                    done_count += 1
                elif st not in ("in_progress", "requires_action"):
                    raise RuntimeError(f"Scene {t['idx'] + 1} ({t['model']}) failed with status: {st}")

        elapsed = int(time.time() - start_ts)
        if done_count == total:
            return
        job.error_message = f"Step 2/4: Rendering 24s Video ({done_count}/{total} scenes ready • {elapsed}s)..."
        db.commit()

    raise TimeoutError(f"24s Auto-Pilot video render timed out ({sum(1 for t in tasks if t['done'])}/{total} scenes done).")


def _extract_video_thumbnail(video_path: Path, thumb_path: Path) -> bool:
    try:
        ffmpeg_exe = _resolve_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            "00:00:01.0",
            "-i",
            str(video_path),
            "-vframes",
            "1",
            "-q:v",
            "3",
            str(thumb_path),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=25)
        return res.returncode == 0 and thumb_path.exists() and thumb_path.stat().st_size > 0
    except Exception:
        logger.warning("[AutoPilot] Thumbnail extraction failed for %s", video_path.name)
        return False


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

    # ONLY return created & saved Auto-Pilot Videos, Posters & Banners (posted or ready for post)
    creations_rows = (
        db.query(ScheduledAutoPost)
        .filter(
            ScheduledAutoPost.user_id == user.id,
            ScheduledAutoPost.status.in_(("posted", "generated_only")),
            ScheduledAutoPost.media_path.isnot(None),
        )
        .order_by(ScheduledAutoPost.executed_at.desc(), ScheduledAutoPost.created_at.desc())
        .limit(50)
        .all()
    )

    plan_cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
    plan_name = plan_cfg["name"]
    can_auto_banner = bool(plan_cfg["features"].get("ai_banner_studio", False))

    valid_cadences = ("smart", "daily", "every_2_days", "every_3_days", "alternate_days", "weekly")
    v_cadence = cfg_row.video_repeat_cadence if cfg_row.video_repeat_cadence in valid_cadences else "every_2_days"
    i_cadence = cfg_row.image_repeat_cadence if cfg_row.image_repeat_cadence in valid_cadences else "daily"

    now_utc = datetime.now(timezone.utc)
    plan_expired = sub.status == "expired" or _aware_utc(sub.expires_at) <= now_utc
    videos_rem = max(0, sub.videos_limit - sub.videos_used)
    images_rem = max(0, sub.images_limit - sub.images_used)

    # Build closest upcoming slots strictly sorted chronologically (only valid, credited, non-expired items!)
    v_next: Optional[datetime] = None
    i_next: Optional[datetime] = None
    upcoming_slots: List[UpcomingAutoPilotSlotOut] = []

    if cfg_row.enabled and not plan_expired:
        if cfg_row.auto_video_enabled and videos_rem > 0 and cfg_row.video_next_run_at:
            cand_v = _aware_utc(cfg_row.video_next_run_at)
            if cand_v >= now_utc - timedelta(minutes=2):
                v_next = cand_v
                upcoming_slots.append(
                    UpcomingAutoPilotSlotOut(
                        media_type="video",
                        label="Video Reel",
                        scheduled_for=cand_v,
                        scheduled_ist_label=format_ist_label(cand_v),
                        auto_instagram_post=bool(cfg_row.video_auto_instagram_post),
                    )
                )

        want_posters = bool(cfg_row.auto_poster_enabled)
        want_banners = bool(cfg_row.auto_banner_enabled) and can_auto_banner
        if (want_posters or want_banners) and images_rem > 0 and cfg_row.image_next_run_at:
            cand_i = _aware_utc(cfg_row.image_next_run_at)
            if cand_i >= now_utc - timedelta(minutes=2):
                i_next = cand_i
                idx_i = cfg_row.image_run_index or 0
                if want_posters and want_banners:
                    next_img_type = "banner" if idx_i % 2 == 1 else "poster"
                elif want_banners:
                    next_img_type = "banner"
                else:
                    next_img_type = "poster"
                upcoming_slots.append(
                    UpcomingAutoPilotSlotOut(
                        media_type=next_img_type,
                        label="Banner" if next_img_type == "banner" else "Poster",
                        scheduled_for=cand_i,
                        scheduled_ist_label=format_ist_label(cand_i),
                        auto_instagram_post=bool(cfg_row.image_auto_instagram_post),
                    )
                )

    upcoming_slots.sort(key=lambda s: s.scheduled_for)
    closest_slot = upcoming_slots[0] if upcoming_slots else None
    next_run_label = (
        f"{closest_slot.label} • {closest_slot.scheduled_ist_label}"
        if closest_slot
        else None
    )

    posted_count = sum(1 for j in creations_rows if j.status == "posted")

    creations_out: List[ScheduledAutoPostOut] = []
    thumb_updated = False
    for j in creations_rows:
        media_file = Path(j.media_path) if j.media_path else None
        if not media_file or not media_file.exists():
            continue

        # Ensure saved videos always have a real extracted video frame thumbnail
        thumb_file = Path(j.thumbnail_path) if j.thumbnail_path else None
        if j.media_type == "video" and (not thumb_file or not thumb_file.exists()):
            candidate_thumb = media_file.with_suffix(".jpg")
            if _extract_video_thumbnail(media_file, candidate_thumb):
                j.thumbnail_path = str(candidate_thumb)
                thumb_file = candidate_thumb
                thumb_updated = True

        has_thumb = bool(thumb_file and thumb_file.exists())
        ver = int(j.executed_at.timestamp()) if j.executed_at else j.id
        media_url = f"{settings.API_V1_PREFIX}/autopilot/media/{j.id}?v={ver}"
        thumb_url = (
            f"{settings.API_V1_PREFIX}/autopilot/thumb/{j.id}?v={ver}"
            if has_thumb
            else (media_url if j.media_type != "video" else None)
        )
        creations_out.append(
            ScheduledAutoPostOut(
                id=j.id,
                media_type=j.media_type,
                aspect_ratio=j.aspect_ratio,
                campaign_title=j.campaign_title,
                offer_text=j.offer_text,
                scheduled_for=j.executed_at or j.scheduled_for,
                scheduled_ist_label=format_ist_label(j.executed_at or j.scheduled_for),
                status=j.status,
                retry_count=int(getattr(j, "retry_count", 0) or 0),
                max_retries=int(getattr(j, "max_retries", 3) or 3),
                auto_post_instagram=(
                    bool(cfg_row.video_auto_instagram_post)
                    if j.media_type == "video"
                    else bool(cfg_row.image_auto_instagram_post)
                ),
                media_url=media_url,
                thumbnail_url=thumb_url,
                instagram_media_id=j.instagram_media_id,
                instagram_permalink=j.instagram_permalink,
                error_message=j.error_message,
                executed_at=j.executed_at,
            )
        )
    if thumb_updated:
        db.commit()

    return AutoPilotOverviewResponse(
        settings=AutoPilotSettingsIn(
            enabled=bool(cfg_row.enabled),
            auto_video_enabled=bool(cfg_row.auto_video_enabled),
            auto_poster_enabled=bool(cfg_row.auto_poster_enabled),
            auto_banner_enabled=bool(cfg_row.auto_banner_enabled),
            auto_instagram_post=bool(cfg_row.video_auto_instagram_post or cfg_row.image_auto_instagram_post),
            video_schedule_mode="custom" if cfg_row.video_schedule_mode == "custom" else "auto",
            video_preferred_date=normalize_date_dmy(cfg_row.video_preferred_date or cfg_row.preferred_date or ""),
            video_preferred_time=normalize_time_12h(cfg_row.video_preferred_time or cfg_row.preferred_time or "07:00 PM", 19, 0),
            video_repeat_cadence=v_cadence,
            video_auto_instagram_post=bool(cfg_row.video_auto_instagram_post),
            image_schedule_mode="custom" if cfg_row.image_schedule_mode == "custom" else "auto",
            image_preferred_date=normalize_date_dmy(cfg_row.image_preferred_date or cfg_row.preferred_date or ""),
            image_preferred_time=normalize_time_12h(cfg_row.image_preferred_time or "11:30 AM", 11, 30),
            image_repeat_cadence=i_cadence,
            image_auto_instagram_post=bool(cfg_row.image_auto_instagram_post),
            timezone_name=cfg_row.timezone_name or "Asia/Kolkata",
        ),
        instagram_connected=ig_connected,
        instagram_username=ig_username,
        plan_id=sub.plan_id,
        plan_name=plan_name,
        videos_remaining=videos_rem,
        images_remaining=images_rem,
        can_auto_banner=can_auto_banner,
        posted_count=posted_count,
        next_video_run_label=format_ist_label(v_next) if v_next else None,
        next_image_run_label=format_ist_label(i_next) if i_next else None,
        next_run_label=next_run_label,
        upcoming_slots=upcoming_slots,
        creations=creations_out,
        message=message,
    )


def execute_autopilot_job_by_id(job_id: int) -> None:
    """
    Executes a single Auto-Pilot creation end-to-end RIGHT AT ITS SCHEDULED TIME:
    1. Generates real AI Video / Poster / Banner tailored to user's BusinessProfile + Brand Logo.
    2. Saves finished media + thumbnail under `storage/autopilot_media/user_<id>/` so it appears
       on the user's Home Dashboard.
    3. Auto-posts to Instagram if that media type's IG Auto-Post toggle is ON & IG is connected.
    4. Sends Firebase FCM Push Notification + saves Workflow NotificationLog.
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
        if job is None or job.status not in ("queued", "generating", "scheduled", "failed"):
            return

        user = db.query(User).filter(User.id == job.user_id).first()
        if user is None or not getattr(user, "is_active", True):
            job.status = "cancelled"
            job.error_message = "Account inactive or removed."
            job.executed_at = datetime.now(timezone.utc)
            db.commit()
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
            # Plan due date exceeded or 0 credits remaining — DO NOT keep a failed media card!
            # Remove/cancel the uncreated task cleanly and notify the user with the exact reason.
            err_detail = str(getattr(quota_exc, "detail", quota_exc))
            if not (job.media_path and Path(job.media_path).exists()):
                db.delete(job)
            else:
                job.status = "cancelled"
                job.error_message = err_detail
            if kind == "video":
                cfg_row.video_next_run_at = None
            else:
                cfg_row.image_next_run_at = None
            db.commit()
            _notify_credit_exhausted_once(
                db,
                user.id,
                reason_key=f"{kind}_quota_or_due_exceeded",
                title=(
                    "🎬 Auto-Pilot Video Skipped — Limit / Due Date Reached"
                    if kind == "video"
                    else "🖼️ Auto-Pilot Image Skipped — Limit / Due Date Reached"
                ),
                body=err_detail[:220],
            )
            return

        job.status = "generating"
        job.started_at = datetime.now(timezone.utc)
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

        user_media_dir = settings.AUTOPILOT_MEDIA_DIR / f"user_{user.id}"
        user_media_dir.mkdir(parents=True, exist_ok=True)
        token_hex = uuid.uuid4().hex[:12]
        pub_base = _resolve_public_https_base()

        existing_media = Path(job.media_path) if job.media_path else None
        has_existing_media = bool(existing_media and existing_media.exists() and existing_media.stat().st_size > 0)

        if job.media_type == "video":
            if has_existing_media and existing_media is not None:
                # Already generated on a prior attempt — skip AI & retry Instagram publish directly!
                final_mp4 = existing_media
                logger.info("[AutoPilot] Reusing existing 24s video %s for job %s", final_mp4.name, job.id)
            else:
                # Step 1/4: Pick guaranteed-fresh CreativeDNA (never-repeated style, angle & persona)
                # + invent brand-new campaign concept + write 24s (3x8s) commercial storyboard script
                video_dna = pick_fresh_creative_dna(db, user.id, "video")
                job.error_message = (
                    f"Step 1/4: AI crafting fresh '{video_dna.style_label}' ({video_dna.angle_label}) 24s script..."
                )
                db.commit()

                biz_name = profile.business_name if profile else "Your Brand"
                biz_cat = profile.industry_category if profile else "Business"

                fresh_title, fresh_offer, fresh_dir = generate_fresh_autopilot_concept(
                    profile, "video", video_dna, language=lang
                )
                job.campaign_title = fresh_title[:155]
                job.offer_text = fresh_offer[:195]
                db.commit()

                script_req = AdScriptGenerateRequest(
                    campaign_title=job.campaign_title,
                    offer_text=job.offer_text or job.campaign_title,
                    language=lang,
                    duration_seconds=24,
                    ad_style=video_dna.style_id,
                    custom_instructions=(
                        f"Create an agency-grade 24-second (3x8s linked scenes) commercial Instagram Reel "
                        f"for {biz_name} ({biz_cat}) strictly in '{video_dna.style_label}' style with the "
                        f"'{video_dna.angle_label}' angle. Creative direction: {fresh_dir}. "
                        "Ensure continuous 7s+ spoken flow per scene, distinct visual world, zero recycled scripts."
                    ),
                )
                script_res = generate_ad_script(
                    profile,
                    script_req,
                    db=db,
                    user_id=user.id,
                    dna=video_dna,
                    media_type="video",
                    record_history=True,
                )
                if script_res.headline:
                    job.campaign_title = script_res.headline[:155]
                if script_res.instagram_caption:
                    tags_str = " ".join(script_res.hashtags[:8])
                    job.caption = f"{script_res.instagram_caption}\n\n{tags_str}".strip()

                scene_prompts = [
                    sc.veo_clip_prompt.strip()
                    for sc in (script_res.scenes or [])[:3]
                    if sc.veo_clip_prompt and sc.veo_clip_prompt.strip()
                ]
                while len(scene_prompts) < 3:
                    fallback_vp, _ = build_video_prompt_and_script(
                        profile,
                        VideoGenerateRequest(
                            campaign_title=job.campaign_title,
                            offer_text=job.offer_text or job.campaign_title,
                            language=lang,
                            aspect_ratio="9:16",
                            duration_seconds=8,
                            generate_audio=True,
                            ad_style=video_dna.style_id,
                        ),
                        db=db,
                        user_id=user.id,
                        dna=video_dna,
                    )
                    scene_prompts.append(fallback_vp)

                # Step 2/4: Render all 3 linked 8s clips (24s total) in parallel
                clip_paths = [
                    settings.TEMP_VIDEOS_DIR / f"ap_clip_{job.id}_{token_hex}_s{i + 1}.mp4"
                    for i in range(3)
                ]
                temp_files.extend(clip_paths)
                _render_linked_24s_clips(scene_prompts, clip_paths, job, db)

                # Step 3/4: Stitch 3x8s clips seamlessly into ONE 24s HD 9:16 Reel + extract thumbnail
                job.error_message = "Step 3/4: Stitching 3×8s scenes into 24s HD Reel..."
                db.commit()

                final_mp4 = user_media_dir / f"ap_video24s_{job.id}_{token_hex}.mp4"
                thumb_jpg = user_media_dir / f"ap_video24s_{job.id}_{token_hex}.jpg"
                logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
                postprocess_reel_with_ffmpeg(
                    clip_paths=clip_paths,
                    output_path=final_mp4,
                    logo_path=logo_path if logo_path and logo_path.exists() else None,
                    headline_text=job.campaign_title,
                    cta_text=job.offer_text,
                    aspect_ratio="9:16",
                )

                job.media_path = str(final_mp4)
                if _extract_video_thumbnail(final_mp4, thumb_jpg):
                    job.thumbnail_path = str(thumb_jpg)
                # Consume video credit ONLY AFTER 24s MP4 is safely saved on disk!
                consume_quota(db, user, "video")
                db.commit()
                quota_consumed_kind = None

            push_image_url = (
                f"{pub_base}{settings.API_V1_PREFIX}/autopilot/thumb/{job.id}"
                if pub_base and job.thumbnail_path
                else None
            )

            if cfg_row.video_auto_instagram_post and ig_user_id and ig_token:
                job.error_message = f"Step 4/4: Publishing 24s Reel to Instagram ({ig_handle})..."
                db.commit()
                media_id, permalink = publish_reel_resumable(
                    ig_user_id=ig_user_id,
                    access_token=ig_token,
                    video_path=final_mp4,
                    caption=job.caption,
                    share_to_feed=True,
                )
                job.status = "posted"
                job.instagram_media_id = media_id
                job.instagram_permalink = permalink
                job.next_retry_at = None
                job.error_message = None
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="autopilot_posted",
                    title="🚀 Auto-Pilot 24s Reel Posted on Instagram!",
                    body=f"'{job.campaign_title}' (24s AI Reel) is now LIVE on {ig_handle}. Tap to watch on your Dashboard!",
                    data={"screen": "Home", "autopilot_job_id": job.id, "permalink": permalink or ""},
                    channel_id="instagram_publish",
                    image=push_image_url,
                )
            else:
                job.status = "generated_only"
                job.next_retry_at = None
                job.error_message = None
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                vid_reason = (
                    "Video Auto-Post on Instagram is OFF as per your settings."
                    if not cfg_row.video_auto_instagram_post
                    else "Connect Instagram in Profile to enable auto-posting."
                )
                notify_user(
                    db,
                    user.id,
                    category="video_ready",
                    title="🎬 Auto-Pilot 24s Video Ready on Dashboard!",
                    body=f"'{job.campaign_title}' (24s AI Reel) is ready on your Dashboard. {vid_reason}",
                    data={"screen": "Home", "autopilot_job_id": job.id},
                    channel_id="video_renders",
                    image=push_image_url,
                )
        else:
            # Auto Poster (4:5 Feed-native portrait) or Banner (16:9 Feed-native landscape)
            if has_existing_media and existing_media is not None:
                final_png = existing_media
                logger.info("[AutoPilot] Reusing existing image %s for job %s", final_png.name, job.id)
            else:
                img_dna = pick_fresh_creative_dna(db, user.id, job.media_type)
                job.error_message = (
                    f"Step 1/3: AI crafting fresh '{img_dna.style_label}' ({img_dna.angle_label}) {job.media_type} concept..."
                )
                db.commit()

                target_ratio = (
                    job.aspect_ratio
                    if job.aspect_ratio in ("4:5", "9:16", "1:1", "16:9")
                    else "4:5"
                )
                biz_name = profile.business_name if profile else "Your Brand"
                biz_cat = profile.industry_category if profile else "Business"
                biz_aud = profile.target_audience if profile else "Customers"
                biz_tone = profile.brand_tone if profile else "Luxury Modern"

                fresh_title, fresh_offer, fresh_dir = generate_fresh_autopilot_concept(
                    profile, job.media_type, img_dna, language=lang
                )
                job.campaign_title = fresh_title[:155]
                job.offer_text = fresh_offer[:195]
                db.commit()

                # Craft an original Instagram caption aligned with the fresh concept (without double-recording history)
                try:
                    brief_res = generate_ad_script(
                        profile,
                        AdScriptGenerateRequest(
                            campaign_title=job.campaign_title,
                            offer_text=job.offer_text or job.campaign_title,
                            language=lang,
                            duration_seconds=8,
                            custom_instructions=(
                                f"Craft a sharp Instagram caption & hashtags for this {job.media_type} campaign: "
                                f"{fresh_title} — {fresh_offer}. Angle: {img_dna.angle_label}. {fresh_dir}"
                            ),
                        ),
                        db=db,
                        user_id=user.id,
                        dna=img_dna,
                        media_type=job.media_type,
                        record_history=False,
                    )
                    if brief_res.instagram_caption:
                        tags_str = " ".join(brief_res.hashtags[:8])
                        job.caption = f"{brief_res.instagram_caption}\n\n{tags_str}".strip()
                except Exception:
                    pass

                banner_req = BannerGenerateRequest(
                    campaign_title=job.campaign_title,
                    offer_text=job.offer_text or job.campaign_title,
                    language=lang,
                    aspect_ratio=target_ratio,
                    visual_style=img_dna.style_id,
                    custom_instructions=(
                        f"Deeply understand {biz_name} in the {biz_cat} industry targeting {biz_aud} with a {biz_tone} brand identity. "
                        f"Creative Direction: {fresh_dir}. Execute strictly in '{img_dna.style_label}' visual style using "
                        f"'{img_dna.angle_label}' messaging, crisp zero-typo typography, and clean single contact footer."
                    ),
                )
                prompt, _, final_headline = build_banner_prompt_with_dna(
                    profile,
                    banner_req,
                    db=db,
                    user_id=user.id,
                    dna=img_dna,
                    media_type=job.media_type,
                    record_history=True,
                )
                if final_headline:
                    job.campaign_title = final_headline[:155]
                job.error_message = f"Step 2/3: Rendering 4K '{img_dna.style_label}' {job.media_type}..."
                db.commit()

                img_bytes, _ = generate_banner_bytes(prompt=prompt, aspect_ratio=banner_req.aspect_ratio)

                final_png = user_media_dir / f"ap_{job.media_type}_{job.id}_{token_hex}.png"
                final_png.write_bytes(img_bytes)
                job.media_path = str(final_png)
                job.thumbnail_path = str(final_png)
                # Consume image credit ONLY AFTER file is safely generated & saved on disk!
                consume_quota(db, user, "image")
                db.commit()
                quota_consumed_kind = None

            push_image_url = (
                f"{pub_base}{settings.API_V1_PREFIX}/autopilot/thumb/{job.id}"
                if pub_base
                else None
            )

            if cfg_row.image_auto_instagram_post and ig_user_id and ig_token:
                job.error_message = f"Step 3/3: Publishing {job.media_type} to Instagram ({ig_handle})..."
                db.commit()
                jpg_path = settings.TEMP_IG_DIR / f"ap_{token_hex}.jpg"
                temp_files.append(jpg_path)
                convert_to_instagram_jpeg(final_png, jpg_path)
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
                job.next_retry_at = None
                job.error_message = None
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                notify_user(
                    db,
                    user.id,
                    category="autopilot_posted",
                    title=f"🚀 Auto-Pilot {job.media_type.title()} Posted on Instagram!",
                    body=f"'{job.campaign_title}' is now LIVE on {ig_handle} ({placement}). Tap to view on your Dashboard!",
                    data={"screen": "Home", "autopilot_job_id": job.id, "permalink": permalink or ""},
                    channel_id="instagram_publish",
                    image=push_image_url,
                )
            else:
                job.status = "generated_only"
                job.next_retry_at = None
                job.error_message = None
                job.executed_at = datetime.now(timezone.utc)
                cfg_row.last_run_at = job.executed_at
                db.commit()
                img_reason = (
                    "Images Auto-Post on Instagram is OFF as per your settings."
                    if not cfg_row.image_auto_instagram_post
                    else "Connect Instagram in Profile to enable auto-posting."
                )
                notify_user(
                    db,
                    user.id,
                    category="poster_ready",
                    title=f"🖼️ Auto-Pilot {job.media_type.title()} Ready on Dashboard!",
                    body=f"'{job.campaign_title}' was auto-generated. {img_reason}",
                    data={"screen": "Home", "autopilot_job_id": job.id},
                    channel_id="adcraft_default",
                    image=push_image_url,
                )

    except Exception as exc:
        logger.exception("[AutoPilot] Job %s encountered error", job_id)
        try:
            job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
            if job is not None:
                if quota_consumed_kind:
                    refund_quota(db, job.user_id, quota_consumed_kind)  # type: ignore[arg-type]

                cur_retries = int(getattr(job, "retry_count", 0) or 0)
                max_ret = int(getattr(job, "max_retries", 3) or 3)
                err_txt = str(exc)[:300]

                if cur_retries < max_ret:
                    backoff_sec = RETRY_BACKOFF_SECONDS[min(cur_retries, len(RETRY_BACKOFF_SECONDS) - 1)]
                    job.retry_count = cur_retries + 1
                    job.status = "queued"
                    job.next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=backoff_sec)
                    job.error_message = f"Retry {job.retry_count}/{max_ret} scheduled after error: {err_txt}"
                    db.commit()
                    logger.warning(
                        "[AutoPilot] Re-queued job %s for retry %s/%s in %ss",
                        job.id,
                        job.retry_count,
                        max_ret,
                        backoff_sec,
                    )
                else:
                    job.status = "failed"
                    job.next_retry_at = None
                    job.error_message = err_txt
                    job.executed_at = datetime.now(timezone.utc)
                    db.commit()
                    notify_user(
                        db,
                        job.user_id,
                        category="autopilot_failed",
                        title="⚠️ Auto-Pilot Run Failed",
                        body=f"Could not complete '{job.campaign_title}' after {max_ret} retries: {err_txt[:130]}",
                        data={"screen": "Home", "job_id": job.id},
                        channel_id="adcraft_default",
                    )
        except Exception:
            logger.exception("[AutoPilot] Failed while recording job %s retry/failure", job_id)
    finally:
        for f in temp_files:
            f.unlink(missing_ok=True)
        db.close()
        with _EXEC_LOCK:
            _EXECUTING_JOB_IDS.discard(job_id)


def recover_interrupted_autopilot_jobs(include_all_generating: bool = False) -> int:
    """
    Crash & Restart Recovery:
    - On server startup (`include_all_generating=True`): any job left in `generating`
      from a previous crash/restart is immediately re-queued (`status='queued'`) so it
      completes automatically once the service comes back up!
    - During normal runtime (`include_all_generating=False`): recovers any orphaned job
      stuck in `generating` longer than STALE_GENERATING_MINUTES.
    """
    db = SessionLocal()
    recovered = 0
    try:
        now = datetime.now(timezone.utc)
        q = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.status == "generating")
        rows = q.all()
        for row in rows:
            if row.id in _EXECUTING_JOB_IDS:
                continue
            started = _aware_utc(row.started_at or row.created_at)
            is_stale = (now - started) > timedelta(minutes=STALE_GENERATING_MINUTES)
            if include_all_generating or is_stale:
                row.status = "queued"
                row.next_retry_at = None
                row.started_at = None
                row.error_message = "Recovered automatically after service restart — resuming in queue."
                recovered += 1
        if recovered > 0:
            db.commit()
            _QUEUE_WAKE_EVENT.set()
            logger.info("[AutoPilot] Recovered %d interrupted job(s) back into queue.", recovered)
    except Exception:
        logger.exception("[AutoPilot] Error during interrupted-job recovery")
    finally:
        db.close()
    return recovered


def _notify_credit_exhausted_once(
    db: Session,
    user_id: int,
    *,
    reason_key: str,
    title: str,
    body: str,
) -> None:
    """
    Sends a clear FCM push + NotificationLog explaining why Auto-Pilot could not generate
    a Video/Image (0 credits left or plan expired), deduplicated once per 24h per reason_key.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    marker = f'"reason": "{reason_key}"'
    recent = (
        db.query(NotificationLog)
        .filter(
            NotificationLog.user_id == user_id,
            NotificationLog.category == "autopilot_failed",
            NotificationLog.data_json.contains(marker),
            NotificationLog.created_at >= cutoff,
        )
        .first()
    )
    if recent is not None:
        return
    notify_user(
        db,
        user_id,
        category="autopilot_failed",
        title=title,
        body=body,
        data={"screen": "Subscription", "reason": reason_key},
        channel_id="adcraft_default",
    )


def enqueue_due_autopilot_jobs() -> int:
    """
    Just-In-Time Durable Enqueuer:
    Scans active users whose scheduled Date & Time (`video_next_run_at` / `image_next_run_at`)
    has arrived (including any missed window while the server was offline!), inserts a
    persistent `status='queued'` job into SQLite, advances the next cadence slot, and wakes
    the sequential FIFO worker thread.
    If plan is expired or Video/Image credits are exhausted (0 left), notifies the user with
    the exact reason so they know why the creative was not generated!
    """
    db = SessionLocal()
    enqueued = 0
    try:
        now = datetime.now(timezone.utc)
        active_cfgs = (
            db.query(AutoPilotSettings)
            .filter(AutoPilotSettings.enabled.is_(True))
            .all()
        )
        for cfg_row in active_cfgs:
            user = db.query(User).filter(User.id == cfg_row.user_id).first()
            if user is None or not getattr(user, "is_active", True):
                continue
            sub = get_or_create_subscription(db, user)
            plan_cfg = PLAN_CATALOG.get(sub.plan_id, PLAN_CATALOG["trial"])
            plan_name = plan_cfg["name"]

            v_due = (
                cfg_row.auto_video_enabled
                and cfg_row.video_next_run_at is not None
                and _aware_utc(cfg_row.video_next_run_at) <= now
            )
            banner_allowed = bool(plan_cfg["features"].get("ai_banner_studio", False))
            want_posters = bool(cfg_row.auto_poster_enabled)
            want_banners = bool(cfg_row.auto_banner_enabled) and banner_allowed
            i_due = (
                (want_posters or want_banners)
                and cfg_row.image_next_run_at is not None
                and _aware_utc(cfg_row.image_next_run_at) <= now
            )

            plan_expired = (
                sub.status == "expired"
                or _aware_utc(sub.expires_at) <= now
            )
            if plan_expired:
                if v_due or i_due:
                    cfg_row.video_next_run_at = None
                    cfg_row.image_next_run_at = None
                    db.commit()
                    _notify_credit_exhausted_once(
                        db,
                        user.id,
                        reason_key="plan_expired",
                        title="⚠️ Auto-Pilot Stopped — Plan Due Date Exceeded",
                        body=(
                            f"Your scheduled AI Video/Image was skipped because your {plan_name} due date has passed. "
                            "Upgrade to Lite (₹899), Growth (₹2,100), or Scale (₹6,700) to resume Auto-Pilot!"
                        ),
                    )
                continue

            profile = db.query(BusinessProfile).filter(BusinessProfile.user_id == user.id).first()
            topics = _build_campaign_topics(profile)
            brand = profile.business_name if profile else "Our Brand"

            # 1) Video due check (catches missed offline runs too!) -> enqueue into durable SQLite queue
            if v_due:
                if (sub.videos_limit - sub.videos_used) > 0:
                    idx = cfg_row.video_run_index or 0
                    title, offer = topics[idx % len(topics)]
                    job = ScheduledAutoPost(
                        user_id=user.id,
                        media_type="video",
                        aspect_ratio="9:16",
                        campaign_title=title,
                        offer_text=offer,
                        caption=f"{title} — {offer}\n\n#AdCraftAI #{brand.replace(' ', '')} #ReelsIndia",
                        scheduled_for=_aware_utc(cfg_row.video_next_run_at),
                        status="queued",
                        retry_count=0,
                        max_retries=3,
                    )
                    db.add(job)
                    cfg_row.video_run_index = idx + 1
                    cfg_row.video_next_run_at = _compute_next_slot_utc(
                        mode=cfg_row.video_schedule_mode,
                        preferred_date=cfg_row.video_preferred_date,
                        preferred_time=cfg_row.video_preferred_time,
                        cadence=cfg_row.video_repeat_cadence,
                        run_index=idx + 1,
                        default_hour=19,
                        default_min=0,
                        peak_slots=PEAK_HOURS_VIDEO_IST,
                        advance_from_now=True,
                    )
                    db.commit()
                    enqueued += 1
                else:
                    cfg_row.video_next_run_at = None
                    db.commit()
                    _notify_credit_exhausted_once(
                        db,
                        user.id,
                        reason_key="video_credits_exhausted",
                        title="🎬 Auto-Pilot Video Not Created — 0 Credits Left",
                        body=(
                            f"Your scheduled AI Video could not be generated because you have used all "
                            f"{sub.videos_used}/{sub.videos_limit} AI Video credits in your {plan_name}. "
                            "Upgrade your plan to unlock more AI Videos!"
                        ),
                    )

            # 2) Images (Poster / Banner) due check -> enqueue into durable SQLite queue
            if i_due:
                if (sub.images_limit - sub.images_used) > 0:
                    idx = cfg_row.image_run_index or 0
                    if want_posters and want_banners:
                        mtype, ratio = ("banner", "16:9") if idx % 2 == 1 else ("poster", "4:5")
                    elif want_banners:
                        mtype, ratio = ("banner", "16:9")
                    else:
                        mtype, ratio = ("poster", "4:5")

                    title, offer = topics[(idx + 2) % len(topics)]
                    job = ScheduledAutoPost(
                        user_id=user.id,
                        media_type=mtype,
                        aspect_ratio=ratio,
                        campaign_title=title,
                        offer_text=offer,
                        caption=f"{title} — {offer}\n\n#AdCraftAI #{brand.replace(' ', '')} #BrandPoster",
                        scheduled_for=_aware_utc(cfg_row.image_next_run_at),
                        status="queued",
                        retry_count=0,
                        max_retries=3,
                    )
                    db.add(job)
                    cfg_row.image_run_index = idx + 1
                    cfg_row.image_next_run_at = _compute_next_slot_utc(
                        mode=cfg_row.image_schedule_mode,
                        preferred_date=cfg_row.image_preferred_date,
                        preferred_time=cfg_row.image_preferred_time,
                        cadence=cfg_row.image_repeat_cadence,
                        run_index=idx + 1,
                        default_hour=11,
                        default_min=30,
                        peak_slots=PEAK_HOURS_IMAGE_IST,
                        advance_from_now=True,
                    )
                    db.commit()
                    enqueued += 1
                else:
                    cfg_row.image_next_run_at = None
                    db.commit()
                    _notify_credit_exhausted_once(
                        db,
                        user.id,
                        reason_key="image_credits_exhausted",
                        title="🖼️ Auto-Pilot Image Not Created — 0 Credits Left",
                        body=(
                            f"Your scheduled AI Poster/Banner could not be generated because you have used all "
                            f"{sub.images_used}/{sub.images_limit} AI Image credits in your {plan_name}. "
                            "Upgrade your plan to unlock up to 128 AI Images!"
                        ),
                    )

        if enqueued > 0:
            _QUEUE_WAKE_EVENT.set()
            logger.info("[AutoPilot] Enqueued %d due job(s) into persistent FIFO queue.", enqueued)
    except Exception:
        logger.exception("[AutoPilot] Error scanning due schedules")
    finally:
        db.close()
    return enqueued


def _pick_next_queued_job_id() -> Optional[int]:
    db = SessionLocal()
    try:
        now = datetime.now(timezone.utc)
        row = (
            db.query(ScheduledAutoPost)
            .filter(
                ScheduledAutoPost.status == "queued",
                or_(
                    ScheduledAutoPost.next_retry_at.is_(None),
                    ScheduledAutoPost.next_retry_at <= now,
                ),
            )
            .order_by(ScheduledAutoPost.scheduled_for.asc(), ScheduledAutoPost.id.asc())
            .first()
        )
        return row.id if row is not None else None
    except Exception:
        logger.exception("[AutoPilot] Error fetching next queued job")
        return None
    finally:
        db.close()


def process_due_autopilot_jobs() -> int:
    """
    Public tick trigger (used by `/api/autopilot/cron-tick` and Super Admin `Run Due Scheduler Check`):
    Recovers any stale jobs, enqueues any due/missed schedule slots, and wakes the FIFO queue worker.
    """
    recovered = recover_interrupted_autopilot_jobs(include_all_generating=False)
    enqueued = enqueue_due_autopilot_jobs()
    if recovered > 0 or enqueued > 0:
        _QUEUE_WAKE_EVENT.set()
    return recovered + enqueued


def start_autopilot_background_scheduler() -> None:
    """
    Starts two crash-proof daemon threads on FastAPI startup:
      1. Enqueuer Thread: Immediately recovers interrupted jobs from prior crash/restart +
         catches any missed schedules while offline, then checks every 20 seconds.
      2. Persistent FIFO Queue Worker: Processes queued jobs sequentially ONE-BY-ONE so
         no API rate-limit storm or FFmpeg memory crash can kill tasks, with automatic
         3x retry on transient errors.
    """
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return
        _SCHEDULER_STARTED = True

    def _enqueuer_loop() -> None:
        global _LAST_SCHEDULER_HEARTBEAT
        logger.info("[AutoPilot] Crash-recovery & due-schedule enqueuer started (20s interval).")
        try:
            _LAST_SCHEDULER_HEARTBEAT = datetime.now(timezone.utc)
            # 1) Immediately recover any tasks interrupted when the server restarted/crashed
            recover_interrupted_autopilot_jobs(include_all_generating=True)
            # 2) Short boot settle, then immediately catch up any missed scheduled slots!
            time.sleep(5)
            _LAST_SCHEDULER_HEARTBEAT = datetime.now(timezone.utc)
            enqueue_due_autopilot_jobs()
        except Exception:
            logger.exception("[AutoPilot] Startup recovery tick error")

        while True:
            try:
                time.sleep(20)
                _LAST_SCHEDULER_HEARTBEAT = datetime.now(timezone.utc)
                recover_interrupted_autopilot_jobs(include_all_generating=False)
                enqueue_due_autopilot_jobs()
            except Exception:
                logger.exception("[AutoPilot] Enqueuer loop error (continuing safely)")

    def _fifo_worker_loop() -> None:
        logger.info("[AutoPilot] Sequential FIFO queue worker thread started.")
        time.sleep(3)
        while True:
            try:
                next_job_id = _pick_next_queued_job_id()
                if next_job_id is not None:
                    logger.info("[AutoPilot] FIFO worker executing job_id=%s", next_job_id)
                    execute_autopilot_job_by_id(next_job_id)
                    # Brief cool-down between sequential jobs to respect API limits
                    time.sleep(2)
                    continue
                # Wait cleanly until woken by enqueuer or 15s poll for scheduled retry timers
                _QUEUE_WAKE_EVENT.wait(timeout=15)
                _QUEUE_WAKE_EVENT.clear()
            except Exception:
                logger.exception("[AutoPilot] FIFO worker loop caught unexpected error (staying alive)")
                time.sleep(5)

    threading.Thread(target=_enqueuer_loop, daemon=True, name="autopilot-enqueuer").start()
    threading.Thread(target=_fifo_worker_loop, daemon=True, name="autopilot-fifo-worker").start()
