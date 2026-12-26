import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import ScheduledAutoPost, User
from app.schemas import AutoPilotOverviewResponse, AutoPilotSettingsIn
from app.services.autopilot_service import (
    build_autopilot_overview,
    execute_autopilot_job_by_id,
    get_or_create_autopilot_settings,
    normalize_date_dmy,
    normalize_time_12h,
    process_due_autopilot_jobs,
    rebuild_autopilot_schedule,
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
    Returns user's separate Video & Images Auto-Pilot configurations, Instagram status,
    remaining plan quotas, and upcoming/completed auto-post schedule.
    """
    return build_autopilot_overview(db, current_user)


@router.post("/settings", response_model=AutoPilotOverviewResponse)
def save_autopilot_settings(
    payload: AutoPilotSettingsIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AutoPilotOverviewResponse:
    """
    Saves separate Video & Images Auto-Pilot configurations (d-m-Y dates & 12-hour times)
    and automatically rebuilds the upcoming plan-matched schedule queue.
    """
    row = get_or_create_autopilot_settings(db, current_user.id)
    row.enabled = payload.enabled
    row.auto_video_enabled = payload.auto_video_enabled
    row.auto_poster_enabled = payload.auto_poster_enabled
    row.auto_banner_enabled = payload.auto_banner_enabled
    row.auto_instagram_post = payload.auto_instagram_post

    # Save separate Video schedule (normalized to d-m-Y & 12h AM/PM) + own IG Auto-Post flag
    row.video_schedule_mode = payload.video_schedule_mode
    row.video_preferred_date = normalize_date_dmy(payload.video_preferred_date)
    row.video_preferred_time = normalize_time_12h(payload.video_preferred_time, 19, 0)
    row.video_repeat_cadence = payload.video_repeat_cadence
    row.video_auto_instagram_post = payload.video_auto_instagram_post

    # Save separate Images (Poster/Banner) schedule (normalized to d-m-Y & 12h AM/PM) + own IG Auto-Post flag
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

    queued = rebuild_autopilot_schedule(db, current_user, row)

    if row.enabled:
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
            body=f"{len(queued)} upcoming AI creatives queued (Videos: {v_desc} • Images: {i_desc}).",
            data={"screen": "Profile"},
            channel_id="adcraft_default",
        )
        msg = f"Auto-Pilot active! {len(queued)} upcoming posts queued for Videos & Images."
    else:
        notify_user_async(
            current_user.id,
            category="autopilot_scheduled",
            title="⏸️ AI Auto-Pilot Paused",
            body="Upcoming automatic creations & Instagram posts have been paused.",
            data={"screen": "Profile"},
            channel_id="adcraft_default",
        )
        msg = "Auto-Pilot paused."

    return build_autopilot_overview(db, current_user, message=msg)


@router.delete("/schedule/{job_id}", response_model=AutoPilotOverviewResponse)
def cancel_scheduled_autopost(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AutoPilotOverviewResponse:
    job = (
        db.query(ScheduledAutoPost)
        .filter(
            ScheduledAutoPost.id == job_id,
            ScheduledAutoPost.user_id == current_user.id,
        )
        .first()
    )
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled auto-post not found.",
        )
    job.status = "cancelled"
    db.commit()
    return build_autopilot_overview(db, current_user, message="Scheduled item removed.")


@router.post("/run-now/{job_id}")
def run_autopost_immediately(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Triggers immediate background execution of a scheduled Auto-Pilot item
    (generates AI creative -> publishes to Instagram -> fires FCM push).
    """
    job = (
        db.query(ScheduledAutoPost)
        .filter(
            ScheduledAutoPost.id == job_id,
            ScheduledAutoPost.user_id == current_user.id,
        )
        .first()
    )
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled auto-post not found.",
        )
    if job.status not in ("scheduled", "failed"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"This item is already '{job.status}'.",
        )

    threading.Thread(
        target=execute_autopilot_job_by_id,
        args=(job.id,),
        daemon=True,
    ).start()
    overview = build_autopilot_overview(db, current_user)
    return {
        "ok": True,
        "status": "started",
        "message": f"Auto-Pilot started generating '{job.campaign_title}'. You'll get a push notification once live!",
        "overview": overview.model_dump(mode="json"),
    }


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
