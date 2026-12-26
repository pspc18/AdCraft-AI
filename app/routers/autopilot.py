from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import ScheduledAutoPost, User
from app.schemas import AutoPilotOverviewResponse, AutoPilotSettingsIn
from app.services.autopilot_service import (
    build_autopilot_overview,
    get_or_create_autopilot_settings,
    normalize_date_dmy,
    normalize_time_12h,
    process_due_autopilot_jobs,
    sync_autopilot_next_runs,
)
from app.services.fcm_service import notify_user_async

router = APIRouter(prefix="/autopilot", tags=["AI Auto-Pilot Scheduler"])
settings = get_settings()


@router.get("/settings", response_model=AutoPilotOverviewResponse)
def get_autopilot_settings(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AutoPilotOverviewResponse:
    """
    Returns user's separate Video & Images Auto-Pilot configurations, next scheduled
    run timestamps, Instagram status, and live Auto-Pilot creations for the Dashboard.
    """
    return build_autopilot_overview(db, current_user)


@router.post("/settings", response_model=AutoPilotOverviewResponse)
def save_autopilot_settings(
    payload: AutoPilotSettingsIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AutoPilotOverviewResponse:
    """
    Saves separate Video & Images Auto-Pilot configurations (d-m-Y dates, 12h times,
    and per-type Instagram Auto-Post toggles). Does NOT pre-create tasks in advance —
    tasks are created on-time by the backend scheduler at the selected date & time!
    """
    row = get_or_create_autopilot_settings(db, current_user.id)
    row.enabled = payload.enabled
    row.auto_video_enabled = payload.auto_video_enabled
    row.auto_poster_enabled = payload.auto_poster_enabled
    row.auto_banner_enabled = payload.auto_banner_enabled

    # Save separate Video schedule + own IG Auto-Post flag
    row.video_schedule_mode = payload.video_schedule_mode
    row.video_preferred_date = normalize_date_dmy(payload.video_preferred_date)
    row.video_preferred_time = normalize_time_12h(payload.video_preferred_time, 19, 0)
    row.video_repeat_cadence = payload.video_repeat_cadence
    row.video_auto_instagram_post = payload.video_auto_instagram_post

    # Save separate Images (Poster/Banner) schedule + own IG Auto-Post flag
    row.image_schedule_mode = payload.image_schedule_mode
    row.image_preferred_date = normalize_date_dmy(payload.image_preferred_date)
    row.image_preferred_time = normalize_time_12h(payload.image_preferred_time, 11, 30)
    row.image_repeat_cadence = payload.image_repeat_cadence
    row.image_auto_instagram_post = payload.image_auto_instagram_post

    # Keep legacy columns mirrored cleanly
    row.auto_instagram_post = bool(payload.video_auto_instagram_post or payload.image_auto_instagram_post)
    row.schedule_mode = row.video_schedule_mode
    row.preferred_date = row.video_preferred_date
    row.preferred_time = row.video_preferred_time
    row.repeat_cadence = row.video_repeat_cadence
    row.timezone_name = payload.timezone_name or "Asia/Kolkata"

    db.commit()
    db.refresh(row)

    # Compute just-in-time next run timestamps (zero pre-created tasks!)
    sync_autopilot_next_runs(db, current_user, row)
    overview = build_autopilot_overview(db, current_user)

    if row.enabled:
        warnings = []
        if row.auto_video_enabled and overview.videos_remaining <= 0:
            warnings.append(f"0 AI Video credits left in {overview.plan_name}")
        if (row.auto_poster_enabled or row.auto_banner_enabled) and overview.images_remaining <= 0:
            warnings.append(f"0 AI Image credits left in {overview.plan_name}")

        if warnings:
            warn_str = " & ".join(warnings)
            notify_user_async(
                current_user.id,
                category="autopilot_failed",
                title="⚠️ Auto-Pilot Credit Limit Reached",
                body=f"Scheduled creatives cannot generate for items with {warn_str}. Upgrade your plan to unlock more credits!",
                data={"screen": "Subscription", "reason": "credits_exhausted_on_save"},
                channel_id="adcraft_default",
            )
            msg = f"Auto-Pilot saved, but {warn_str}. Upgrade your plan to generate!"
        else:
            v_desc = (
                "Smart Auto"
                if row.video_schedule_mode == "auto"
                else f"{row.video_preferred_date} at {row.video_preferred_time}"
            )
            i_desc = (
                "Smart Auto"
                if row.image_schedule_mode == "auto"
                else f"{row.image_preferred_date} at {row.image_preferred_time}"
            )
            notify_user_async(
                current_user.id,
                category="autopilot_scheduled",
                title="🤖 AI Auto-Pilot Activated!",
                body=f"Your brand ads will auto-create on time (Videos: {v_desc} • Images: {i_desc}) & show on your Dashboard.",
                data={"screen": "Home"},
                channel_id="adcraft_default",
            )
            msg = "AI Auto-Pilot is ON! Creatives will be generated & posted right on your selected date & time."
    else:
        notify_user_async(
            current_user.id,
            category="autopilot_scheduled",
            title="⏸️ AI Auto-Pilot Paused",
            body="Automatic scheduled creations & Instagram posts have been paused.",
            data={"screen": "Home"},
            channel_id="adcraft_default",
        )
        msg = "AI Auto-Pilot paused."

    overview.message = msg
    return overview


@router.get("/media/{job_id}")
def get_autopilot_media(
    job_id: int,
    db: Session = Depends(get_db),
) -> FileResponse:
    job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
    if job is None or not job.media_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Auto-Pilot media not found.")
    file_path = Path(job.media_path)
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file missing on server.")
    media_type = "video/mp4" if file_path.suffix.lower() == ".mp4" else "image/png"
    return FileResponse(file_path, media_type=media_type)


@router.get("/thumb/{job_id}")
def get_autopilot_thumbnail(
    job_id: int,
    db: Session = Depends(get_db),
) -> FileResponse:
    job = db.query(ScheduledAutoPost).filter(ScheduledAutoPost.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Auto-Pilot thumbnail not found.")
    raw_path = job.thumbnail_path or (job.media_path if job.media_type != "video" else None)
    if not raw_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail not available.")
    file_path = Path(raw_path)
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail missing on server.")
    media_type = "image/jpeg" if file_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return FileResponse(file_path, media_type=media_type)


@router.post("/cron-tick")
def cron_tick_autopilot(
    x_cron_secret: Optional[str] = Header(default=None),
) -> Dict[str, int]:
    expected = (settings.CRON_SECRET or "").strip()
    if not expected or (x_cron_secret or "").strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Cron-Secret header.",
        )
    count = process_due_autopilot_jobs()
    return {"dispatched": count}
