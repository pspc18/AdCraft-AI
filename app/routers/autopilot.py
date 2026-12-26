import threading
from typing import Dict, Optional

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
    Returns user's Auto-Pilot configuration, Instagram connection state,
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
    Saves Auto-Pilot toggles (Auto Video, Auto Poster, Auto Banner, Auto Instagram Post)
    and Schedule Mode (Smart Auto Peak Times vs Custom Date & Time), then automatically
    builds the upcoming schedule queue matched to the user's plan quota.
    """
    row = get_or_create_autopilot_settings(db, current_user.id)
    row.enabled = payload.enabled
    row.auto_video_enabled = payload.auto_video_enabled
    row.auto_poster_enabled = payload.auto_poster_enabled
    row.auto_banner_enabled = payload.auto_banner_enabled
    row.auto_instagram_post = payload.auto_instagram_post
    row.schedule_mode = payload.schedule_mode
    row.preferred_date = payload.preferred_date.strip()
    row.preferred_time = payload.preferred_time.strip() or "19:00"
    row.repeat_cadence = payload.repeat_cadence
    row.timezone_name = payload.timezone_name or "Asia/Kolkata"
    db.commit()
    db.refresh(row)

    queued = rebuild_autopilot_schedule(db, current_user, row)

    if row.enabled:
        mode_desc = (
            "Smart Peak-Time Auto Schedule"
            if row.schedule_mode == "auto"
            else f"Custom Schedule ({row.preferred_date or 'Tomorrow'} at {row.preferred_time} IST)"
        )
        notify_user_async(
            current_user.id,
            category="autopilot_scheduled",
            title="🤖 AI Auto-Pilot Activated!",
            body=f"{len(queued)} upcoming AI creatives queued using {mode_desc}. We'll notify you as each posts!",
            data={"screen": "Profile"},
            channel_id="adcraft_default",
        )
        msg = f"Auto-Pilot active! {len(queued)} upcoming posts queued based on your plan."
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


@router.delete("/schedule/{job_id}")
def cancel_scheduled_autopost(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, bool]:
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
    return {"cancelled": True}


@router.post("/run-now/{job_id}")
def run_autopost_immediately(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, str]:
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
    return {
        "status": "started",
        "message": f"Auto-Pilot started generating '{job.campaign_title}'. You'll get a push notification once live!",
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
