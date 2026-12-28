from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Set, Tuple
import json
import logging
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import BusinessProfile, NotificationLog, User
from app.schemas import (
    AdScriptGenerateRequest,
    AdScriptGenerateResponse,
    BannerGenerateRequest,
    RefineAdScriptRequest,
    VideoGenerateRequest,
    VideoJobCreateResponse,
    VideoJobStatusResponse,
)
from app.services.demo_media_service import (
    render_demo_banner_png,
    render_demo_reel_mp4,
)
from app.services.fal_service import (
    download_fal_video_to_temp,
    generate_fal_banner_bytes,
    poll_fal_veo_job,
    start_fal_veo_video_job,
)
from app.services.creative_diversity_service import (
    get_user_creative_diversity_catalog,
    pick_fresh_creative_dna,
    record_creative_history,
)
from app.services.gemini_service import (
    build_banner_prompt_with_dna,
    build_video_prompt_and_script,
    download_veo_video_to_temp,
    generate_ad_script,
    generate_banner_bytes,
    poll_omni_video_job,
    poll_veo_video_operation,
    refine_ad_script,
    save_omni_video_to_temp,
    start_omni_video_job,
    start_veo_video_job,
)
from app.services.fcm_service import notify_user_async
from app.services.subscription_service import (
    assert_can_generate,
    assert_feature_access,
    consume_quota,
    refund_quota,
)
from app.services.video_postprocess import postprocess_reel_with_ffmpeg

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/generate", tags=["AI Generation"])
settings = get_settings()


@dataclass
class SceneClipTask:
    index: int
    prompt: str
    provider: str  # "fal" | "google_omni" | "google"
    operation: Any
    model_used: str
    status: str = "processing"  # "processing" | "downloaded" | "failed"
    clip_path: Optional[Path] = None
    error: Optional[str] = None


@dataclass
class VideoJobRecord:
    job_id: str
    user_id: int
    status: str  # "processing" | "completed" | "failed"
    provider: str  # "fal" | "google" | "google_omni" | "multi_scene" | "demo"
    operation: Any
    optimized_prompt: str
    voiceover_script: str
    campaign_title: str
    offer_text: str
    language: str = "Hinglish"
    aspect_ratio: str = "9:16"
    model_used: str = ""
    is_demo: bool = False
    temp_file_path: Optional[Path] = None
    error: Optional[str] = None
    scene_tasks: List[SceneClipTask] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


_VIDEO_JOBS: Dict[str, VideoJobRecord] = {}
_JOBS_LOCK = Lock()

# Per-user anti-spam cooldown & concurrent in-flight lock to minimize AI Studio credit usage
_LAST_REQUEST_TS: Dict[Tuple[int, str], float] = {}
_IN_FLIGHT_SLOTS: Set[Tuple[int, str]] = set()
_RATE_LOCK = Lock()


def _acquire_ai_slot(user_id: int, kind: str, cooldown_sec: int) -> None:
    now = time.monotonic()
    slot = (user_id, kind)
    with _RATE_LOCK:
        if slot in _IN_FLIGHT_SLOTS:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"A {kind} generation is already in progress. Please wait for it to finish to avoid duplicate AI charges.",
            )
        last_ts = _LAST_REQUEST_TS.get(slot, 0.0)
        elapsed = now - last_ts
        if last_ts > 0 and elapsed < cooldown_sec:
            wait_left = max(1, int(cooldown_sec - elapsed))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Please wait {wait_left}s before starting another {kind} generation to protect your AI Studio credits.",
            )
        _IN_FLIGHT_SLOTS.add(slot)
        _LAST_REQUEST_TS[slot] = now


def _release_ai_slot(user_id: int, kind: str, failed: bool = False) -> None:
    slot = (user_id, kind)
    with _RATE_LOCK:
        _IN_FLIGHT_SLOTS.discard(slot)
        if failed:
            # Don't penalize user with full cooldown if upstream failed immediately
            _LAST_REQUEST_TS.pop(slot, None)


def _cleanup_expired_temp_videos() -> None:
    now = datetime.now(timezone.utc).timestamp()
    for file_path in settings.TEMP_VIDEOS_DIR.glob("*.mp4"):
        try:
            age = now - file_path.stat().st_mtime
            if age > settings.TEMP_VIDEO_TTL_SECONDS:
                file_path.unlink(missing_ok=True)
        except OSError:
            pass


def _delete_temp_file_and_job(job_id: str, file_path: Path) -> None:
    try:
        file_path.unlink(missing_ok=True)
        logger.info("Deleted temporary video file after download: %s", file_path.name)
    except OSError as exc:
        logger.warning("Failed to delete temp file %s: %s", file_path, exc)

    with _JOBS_LOCK:
        _VIDEO_JOBS.pop(job_id, None)


def _get_user_profile(user_id: int, db: Session) -> Optional[BusinessProfile]:
    return (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == user_id)
        .first()
    )


@router.get("/capabilities")
def get_ai_capabilities(current_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        "video_provider": settings.VIDEO_PROVIDER,
        "banner_provider": settings.BANNER_PROVIDER,
        "text_model": settings.GEMINI_TEXT_MODEL,
        "video_model": settings.FAL_VIDEO_MODEL if settings.VIDEO_PROVIDER == "fal" else settings.VEO_VIDEO_MODEL,
        "banner_model": settings.FAL_BANNER_MODEL if settings.BANNER_PROVIDER == "fal" else settings.IMAGEN_MODEL,
        "veo_resolution": settings.VEO_RESOLUTION,
        "demo_fallback_enabled": settings.ENABLE_DEMO_FALLBACK,
    }


@router.get("/creative-styles")
def list_creative_styles(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Returns available distinct Video & Visual Art Styles plus the user's unique creative
    count so mobile studios can showcase 'Auto Fresh Mix' and zero-repetition status.
    """
    return get_user_creative_diversity_catalog(db, current_user.id)


@router.post("/script", response_model=AdScriptGenerateResponse)
def create_ad_script(
    payload: AdScriptGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AdScriptGenerateResponse:
    assert_feature_access(
        db,
        current_user,
        "ai_script_studio",
        "AI Scripting & Storyboard Studio unlocks with Lite (₹899 / 28 days) or higher.",
    )
    profile = _get_user_profile(current_user.id, db)

    _acquire_ai_slot(current_user.id, "script", settings.AI_SCRIPT_COOLDOWN_SECONDS)
    failed = False
    try:
        return generate_ad_script(
            profile,
            payload,
            db=db,
            user_id=current_user.id,
            media_type="script",
            record_history=True,
        )
    except RuntimeError as exc:
        failed = True
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        failed = True
        logger.exception("Ad script generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Ad script generation failed: {exc}",
        ) from exc
    finally:
        _release_ai_slot(current_user.id, "script", failed=failed)


@router.post("/script/refine", response_model=AdScriptGenerateResponse)
def refine_existing_ad_script(
    payload: RefineAdScriptRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AdScriptGenerateResponse:
    """
    Edits an existing AI-generated video script using a natural-language user prompt
    (e.g. 'Make it punchier', 'Add 40% Off', 'Switch to Hindi').
    """
    assert_feature_access(
        db,
        current_user,
        "ai_script_studio",
        "AI Script Prompt Editing unlocks with Lite (₹899 / 28 days) or higher.",
    )
    profile = _get_user_profile(current_user.id, db)
    _acquire_ai_slot(current_user.id, "script_refine", 4)
    failed = False
    try:
        return refine_ad_script(profile, payload)
    except RuntimeError as exc:
        failed = True
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        failed = True
        logger.exception("Ad script refine failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not refine script: {exc}",
        ) from exc
    finally:
        _release_ai_slot(current_user.id, "script_refine", failed=failed)


@router.post("/banner")
def generate_banner(
    payload: BannerGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """
    Generates a photorealistic promotional banner via fal.ai (Ideogram v3 / FLUX Pro)
    or Google Imagen, streaming PNG bytes directly without permanent server storage.
    Enforces 7-day trial & paid plan AI Image quota.
    """
    assert_can_generate(db, current_user, "image")
    profile = _get_user_profile(current_user.id, db)
    # Allow sequential slides (2/4, 3/4, 4/4) in a Carousel batch without hitting cooldown!
    is_followup_slide = int(getattr(payload, "slide_total", 0) or 0) >= 2 and int(getattr(payload, "slide_index", 0) or 0) >= 2
    cooldown = 0 if is_followup_slide else settings.AI_BANNER_COOLDOWN_SECONDS
    _acquire_ai_slot(current_user.id, "banner", cooldown)
    is_demo = False
    model_used = settings.FAL_BANNER_MODEL if settings.BANNER_PROVIDER == "fal" else settings.IMAGEN_MODEL
    failed = False

    media_kind = "banner" if payload.aspect_ratio == "16:9" else "poster"
    creative_style_id = ""
    creative_style_label = "Auto Fresh"
    creative_angle_label = ""
    try:
        optimized_prompt, img_dna, _ = build_banner_prompt_with_dna(
            profile,
            payload,
            db=db,
            user_id=current_user.id,
            media_type=media_kind,
            record_history=True,
        )
        creative_style_id = img_dna.style_id
        creative_style_label = img_dna.style_label
        creative_angle_label = img_dna.angle_label
        if settings.BANNER_PROVIDER == "fal" and settings.FAL_KEY:
            image_bytes, model_used = generate_fal_banner_bytes(
                prompt=optimized_prompt,
                aspect_ratio=payload.aspect_ratio,
            )
        else:
            image_bytes, model_used = generate_banner_bytes(
                prompt=optimized_prompt,
                aspect_ratio=payload.aspect_ratio,
            )
    except Exception as exc:
        if settings.ENABLE_DEMO_FALLBACK:
            logger.warning("AI banner provider unavailable (%s); rendering demo banner.", exc)
            is_demo = True
            model_used = "demo-fallback"
            image_bytes = render_demo_banner_png(
                profile=profile,
                campaign_title=payload.campaign_title,
                offer_text=payload.offer_text,
                aspect_ratio=payload.aspect_ratio,
            )
        else:
            failed = True
            logger.exception("Banner generation failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Banner generation failed: {exc}",
            ) from exc
    finally:
        _release_ai_slot(current_user.id, "banner", failed=failed)

    consume_quota(db, current_user, "image")

    media_label = "Banner" if payload.aspect_ratio == "16:9" else "Poster"
    try:
        db.add(
            NotificationLog(
                user_id=current_user.id,
                channel="in_app",
                category="poster_ready",
                title=f"🖼️ AI {media_label} Created!",
                body=f"'{payload.campaign_title}' ({payload.aspect_ratio}) generated and saved to your Creations vault.",
                data_json=json.dumps({"screen": "MyCreations", "aspect_ratio": payload.aspect_ratio}),
                status="sent",
                is_read=False,
            )
        )
        db.commit()
    except Exception:
        db.rollback()

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={
            "X-Aspect-Ratio": payload.aspect_ratio,
            "X-Model-Used": model_used,
            "X-Creative-Style-Id": creative_style_id,
            "X-Creative-Style": creative_style_label,
            "X-Creative-Angle": creative_angle_label,
            "X-Is-Demo": "true" if is_demo else "false",
            "Cache-Control": "no-store",
        },
    )


@router.post("/video", response_model=VideoJobCreateResponse)
def start_video_generation(
    payload: VideoGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VideoJobCreateResponse:
    """
    Crafts a 9:16 commercial Reel prompt + spoken script with Gemini, then starts an
    async Google Veo 3 job via fal.ai (`fal-ai/veo3/fast`) or Google GenAI SDK.
    """
    _cleanup_expired_temp_videos()
    profile = _get_user_profile(current_user.id, db)

    # Smart in-flight check: never permanently lock a user out!
    # 1. If an older job is stale (>180s) or already finished/failed on Google, clear it.
    # 2. If the exact same campaign is already actively rendering, seamlessly re-attach & resume (0 extra AI credits!).
    # 3. If user abandoned a different video by leaving the screen, cancel that old record cleanly.
    now_utc = datetime.now(timezone.utc)
    resume_record: Optional[VideoJobRecord] = None
    with _JOBS_LOCK:
        stale_ids = []
        for jid, existing in list(_VIDEO_JOBS.items()):
            if existing.user_id != current_user.id or existing.status != "processing":
                continue
            age_sec = (now_utc - existing.created_at).total_seconds()
            same_campaign = (
                existing.campaign_title.strip().lower() == payload.campaign_title.strip().lower()
                and existing.offer_text.strip().lower() == payload.offer_text.strip().lower()
            )
            if same_campaign and age_sec < 180:
                resume_record = existing
                break
            # Abandoned or stale previous job -> expire so user is never trapped
            existing.status = "failed"
            existing.error = "Superseded by a newer video request."
            stale_ids.append(jid)
        for jid in stale_ids:
            _VIDEO_JOBS.pop(jid, None)

    if resume_record is not None:
        logger.info("Re-attaching user %s to in-flight video job %s (0 extra AI calls)", current_user.id, resume_record.job_id)
        return VideoJobCreateResponse(
            job_id=resume_record.job_id,
            status="processing",
            optimized_prompt=resume_record.optimized_prompt,
            voiceover_script=resume_record.voiceover_script,
            model_used=resume_record.model_used,
            is_demo=resume_record.is_demo,
            message="Resuming your active AI video render (no duplicate credits used).",
        )

    requested_video_dur = (
        len([p for p in (payload.scene_prompts or []) if p and p.strip()][:4]) * 8
        if len([p for p in (payload.scene_prompts or []) if p and p.strip()]) >= 2
        else int(payload.duration_seconds or 8)
    )
    assert_can_generate(
        db,
        current_user,
        "video",
        requested_duration_seconds=requested_video_dur,
    )
    _acquire_ai_slot(current_user.id, "video", settings.AI_VIDEO_COOLDOWN_SECONDS)
    failed = False
    video_dna = pick_fresh_creative_dna(
        db,
        current_user.id,
        "video",
        preferred_style=getattr(payload, "ad_style", "auto"),
        extra_avoid_titles=getattr(payload, "avoid_recent_titles", None),
    )
    clean_scene_prompts = [p.strip() for p in (payload.scene_prompts or []) if p and p.strip()][:4]

    try:
        if not clean_scene_prompts:
            # Direct Video Studio flow: ALWAYS craft a fresh, original creative script & matched
            # Veo scene prompts FIRST using the Creative Diversity Engine so no script or visual
            # pattern ever repeats across generations!
            target_dur = max(8, min(24, round(int(payload.duration_seconds or 8) / 8) * 8))
            try:
                script_res = generate_ad_script(
                    profile,
                    AdScriptGenerateRequest(
                        campaign_title=payload.campaign_title,
                        offer_text=payload.offer_text,
                        language=payload.language,
                        duration_seconds=target_dur,
                        ad_style=video_dna.style_id,
                        custom_instructions=payload.custom_instructions or "",
                        avoid_recent_titles=payload.avoid_recent_titles or [],
                    ),
                    db=db,
                    user_id=current_user.id,
                    dna=video_dna,
                    media_type="video",
                    record_history=True,
                )
                voiceover_script = script_res.voiceover_script
                visual_prompt = script_res.veo_visual_prompt
                generated_scenes = [
                    sc.veo_clip_prompt.strip()
                    for sc in (script_res.scenes or [])
                    if sc.veo_clip_prompt and sc.veo_clip_prompt.strip()
                ]
                if generated_scenes:
                    clean_scene_prompts = generated_scenes[:3]
                    visual_prompt = generated_scenes[0]
            except Exception as script_exc:
                logger.warning("Direct video pre-script pass fell back to local DNA prompt: %s", script_exc)
                visual_prompt, voiceover_script = build_video_prompt_and_script(
                    profile, payload, db=db, user_id=current_user.id, dna=video_dna
                )
                record_creative_history(
                    db,
                    current_user.id,
                    "video",
                    video_dna,
                    headline=payload.campaign_title,
                    hook_line=voiceover_script[:260],
                    script_excerpt=voiceover_script,
                )
        else:
            visual_prompt, voiceover_script = build_video_prompt_and_script(
                profile, payload, db=db, user_id=current_user.id, dna=video_dna
            )
            record_creative_history(
                db,
                current_user.id,
                "video",
                video_dna,
                headline=payload.campaign_title,
                hook_line=voiceover_script[:260],
                script_excerpt=voiceover_script or " ".join(clean_scene_prompts)[:600],
            )
    except RuntimeError as exc:
        _release_ai_slot(current_user.id, "video", failed=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        _release_ai_slot(current_user.id, "video", failed=True)
        logger.exception("Gemini video script generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate script: {exc}",
        ) from exc

    is_demo = False
    provider = settings.VIDEO_PROVIDER
    operation: Any = None
    model_used = settings.FAL_VIDEO_MODEL if provider == "fal" else settings.VEO_VIDEO_MODEL
    scene_tasks: List[SceneClipTask] = []

    def _launch_single_clip(clip_prompt: str, clip_dur: int) -> Tuple[str, Any, str]:
        if settings.VIDEO_PROVIDER == "fal" and settings.FAL_KEY:
            req_id, mdl = start_fal_veo_video_job(
                visual_prompt=clip_prompt,
                duration_seconds=clip_dur,
                generate_audio=payload.generate_audio,
            )
            return "fal", req_id, mdl
        if settings.VEO_VIDEO_MODEL.startswith("gemini-omni") and not settings.USE_VERTEX_AI:
            inter_id, mdl = start_omni_video_job(
                visual_prompt=clip_prompt,
                aspect_ratio=payload.aspect_ratio,
                duration_seconds=clip_dur,
                resolution=settings.VEO_RESOLUTION,
            )
            return "google_omni", inter_id, mdl
        op, mdl = start_veo_video_job(
            visual_prompt=clip_prompt,
            duration_seconds=clip_dur,
            generate_audio=payload.generate_audio,
        )
        return "google", op, mdl

    try:
        if len(clean_scene_prompts) >= 2:
            # Multi-scene 8s Storyboard mode: launch all 8s clips in parallel and stitch via FFmpeg!
            provider = "multi_scene"
            for idx, sp in enumerate(clean_scene_prompts):
                if idx > 0:
                    time.sleep(0.4)
                clip_prov, clip_op, clip_mdl = _launch_single_clip(sp, 8)
                model_used = clip_mdl
                scene_tasks.append(
                    SceneClipTask(
                        index=idx,
                        prompt=sp,
                        provider=clip_prov,
                        operation=clip_op,
                        model_used=clip_mdl,
                    )
                )
        else:
            single_prompt = clean_scene_prompts[0] if len(clean_scene_prompts) == 1 else visual_prompt
            single_dur = min(15, max(5, payload.duration_seconds))
            provider, operation, model_used = _launch_single_clip(single_prompt, single_dur)
            visual_prompt = single_prompt
    except Exception as exc:
        if settings.ENABLE_DEMO_FALLBACK:
            logger.warning("Veo video provider unavailable (%s); falling back to demo reel.", exc)
            provider = "demo"
            is_demo = True
            model_used = "demo-fallback"
            scene_tasks = []
        else:
            failed = True
            logger.exception("Video generation job creation failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to start video generation: {exc}",
            ) from exc
    finally:
        _release_ai_slot(current_user.id, "video", failed=failed)

    job_id = uuid.uuid4().hex
    record = VideoJobRecord(
        job_id=job_id,
        user_id=current_user.id,
        status="processing",
        provider=provider,
        operation=operation,
        optimized_prompt=visual_prompt,
        voiceover_script=voiceover_script,
        campaign_title=payload.campaign_title,
        offer_text=payload.offer_text,
        language=payload.language,
        aspect_ratio=payload.aspect_ratio,
        model_used=model_used,
        is_demo=is_demo,
        scene_tasks=scene_tasks,
    )
    with _JOBS_LOCK:
        _VIDEO_JOBS[job_id] = record

    consume_quota(db, current_user, "video")

    return VideoJobCreateResponse(
        job_id=job_id,
        status="processing",
        optimized_prompt=visual_prompt,
        voiceover_script=voiceover_script,
        model_used=model_used,
        is_demo=is_demo,
        creative_style_id=video_dna.style_id,
        creative_style_label=video_dna.style_label,
        creative_angle_label=video_dna.angle_label,
        message=(
            f"Rendering {len(scene_tasks)} linked 8s scenes ({len(scene_tasks) * 8}s) in '{video_dna.style_label}' style!"
            if len(scene_tasks) >= 2
            else (
                f"Google AI ({model_used}) '{video_dna.style_label}' {payload.aspect_ratio} video ad started."
                if not is_demo
                else "Rendering Demo Preview Reel."
            )
        ),
    )


@router.get("/video/status/{job_id}", response_model=VideoJobStatusResponse)
def get_video_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VideoJobStatusResponse:
    with _JOBS_LOCK:
        record = _VIDEO_JOBS.get(job_id)

    if record is None or record.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video generation job not found.",
        )

    if record.status == "completed" and record.temp_file_path and record.temp_file_path.exists():
        return VideoJobStatusResponse(
            job_id=job_id,
            status="completed",
            download_url=f"/api/generate/video/download/{job_id}",
            optimized_prompt=record.optimized_prompt,
            voiceover_script=record.voiceover_script,
            model_used=record.model_used,
            is_demo=record.is_demo,
        )

    if record.status == "failed":
        return VideoJobStatusResponse(
            job_id=job_id,
            status="failed",
            error=record.error or "Video generation failed.",
            model_used=record.model_used,
            is_demo=record.is_demo,
        )

    temp_path = settings.TEMP_VIDEOS_DIR / f"{job_id}.mp4"

    # --- Multi-Scene 8s Parallel Render + FFmpeg Stitch Branch ---
    if record.provider == "multi_scene" and record.scene_tasks:
        total_clips = len(record.scene_tasks)
        done_count = 0

        for task in record.scene_tasks:
            if task.status == "downloaded" and task.clip_path and task.clip_path.exists():
                done_count += 1
                continue

            clip_file = settings.TEMP_VIDEOS_DIR / f"{job_id}_s{task.index}.mp4"
            try:
                if task.provider == "fal":
                    state, res = poll_fal_veo_job(task.model_used, str(task.operation))
                    if state == "completed":
                        download_fal_video_to_temp(res, clip_file)
                        task.clip_path = clip_file
                        task.status = "downloaded"
                        done_count += 1
                elif task.provider == "google_omni":
                    inter = poll_omni_video_job(str(task.operation))
                    st = getattr(inter, "status", "in_progress")
                    if st == "completed":
                        save_omni_video_to_temp(inter, str(clip_file))
                        task.clip_path = clip_file
                        task.status = "downloaded"
                        done_count += 1
                    elif st not in ("in_progress", "requires_action"):
                        raise RuntimeError(f"Scene {task.index + 1} ended with status '{st}'")
                else:
                    updated_op = poll_veo_video_operation(task.operation)
                    task.operation = updated_op
                    if getattr(updated_op, "done", False):
                        if getattr(updated_op, "error", None):
                            raise RuntimeError(str(updated_op.error))
                        download_veo_video_to_temp(updated_op, str(clip_file))
                        task.clip_path = clip_file
                        task.status = "downloaded"
                        done_count += 1
            except Exception as exc:
                logger.exception("Scene %d failed for multi-scene job %s", task.index + 1, job_id)
                for t in record.scene_tasks:
                    if t.clip_path:
                        t.clip_path.unlink(missing_ok=True)
                record.status = "failed"
                record.error = f"Scene {task.index + 1}/{total_clips} failed: {exc}"
                refund_quota(db, current_user.id, "video")
                notify_user_async(
                    current_user.id,
                    category="video_failed",
                    title="⚠️ AI Video Render Interrupted",
                    body=f"Scene {task.index + 1} for '{record.campaign_title}' hit an error. Tap to retry cleanly.",
                    data={"screen": "VideoCreator", "job_id": job_id},
                    channel_id="video_renders",
                )
                return VideoJobStatusResponse(
                    job_id=job_id,
                    status="failed",
                    error=record.error,
                    model_used=record.model_used,
                    is_demo=False,
                )

        if done_count < total_clips:
            return VideoJobStatusResponse(
                job_id=job_id,
                status="processing",
                progress_message=f"Rendered {done_count}/{total_clips} scenes (8s each) — synthesizing remaining clips...",
                optimized_prompt=record.optimized_prompt,
                voiceover_script=record.voiceover_script,
                model_used=record.model_used,
                is_demo=False,
            )

        # All scenes downloaded -> Stitch seamlessly with FFmpeg into ONE continuous MP4!
        ordered_clips = [t.clip_path for t in sorted(record.scene_tasks, key=lambda x: x.index) if t.clip_path]
        try:
            profile = _get_user_profile(current_user.id, db)
            logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
            postprocess_reel_with_ffmpeg(
                clip_paths=ordered_clips,
                output_path=temp_path,
                logo_path=logo_path if logo_path and logo_path.exists() else None,
                headline_text=record.campaign_title,
                cta_text=record.offer_text,
                aspect_ratio=record.aspect_ratio,
            )
        except Exception as exc:
            logger.exception("FFmpeg stitch failed for job %s", job_id)
            temp_path.unlink(missing_ok=True)
            record.status = "failed"
            record.error = f"Failed to combine {total_clips} scenes: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )
        finally:
            for c in ordered_clips:
                c.unlink(missing_ok=True)

        record.status = "completed"
        record.temp_file_path = temp_path
        notify_user_async(
            current_user.id,
            category="video_ready",
            title=f"🎬 Your {total_clips * 8}s AI Reel is Ready!",
            body=f"'{record.campaign_title}' finished stitching {total_clips} HD scenes. Tap to preview & post!",
            data={"screen": "MyCreations", "job_id": job_id},
            channel_id="video_renders",
        )
        return VideoJobStatusResponse(
            job_id=job_id,
            status="completed",
            download_url=f"/api/generate/video/download/{job_id}",
            progress_message=f"Combined all {total_clips}×8s scenes into {total_clips * 8}s HD video!",
            optimized_prompt=record.optimized_prompt,
            voiceover_script=record.voiceover_script,
            model_used=record.model_used,
            is_demo=False,
        )

    # --- Demo Fallback Branch ---
    if record.provider == "demo":
        try:
            profile = _get_user_profile(current_user.id, db)
            render_demo_reel_mp4(
                destination_path=temp_path,
                profile=profile,
                campaign_title=record.campaign_title,
                offer_text=record.offer_text,
                voiceover_script=record.voiceover_script,
                language=record.language,
            )
            record.status = "completed"
            record.temp_file_path = temp_path
            return VideoJobStatusResponse(
                job_id=job_id,
                status="completed",
                download_url=f"/api/generate/video/download/{job_id}",
                optimized_prompt=record.optimized_prompt,
                voiceover_script=record.voiceover_script,
                model_used=record.model_used,
                is_demo=True,
            )
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            record.status = "failed"
            record.error = f"Demo reel rendering failed: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=True,
            )

    # --- fal.ai Google Veo 3 Branch ---
    if record.provider == "fal":
        try:
            state, result = poll_fal_veo_job(record.model_used, str(record.operation))
        except Exception as exc:
            logger.exception("Error polling fal.ai Veo 3 job %s", job_id)
            record.status = "failed"
            record.error = f"fal.ai Veo polling error: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )

        if state != "completed":
            return VideoJobStatusResponse(
                job_id=job_id,
                status="processing",
                optimized_prompt=record.optimized_prompt,
                voiceover_script=record.voiceover_script,
                model_used=record.model_used,
                is_demo=False,
            )

        try:
            download_fal_video_to_temp(result, temp_path)
            profile = _get_user_profile(current_user.id, db)
            logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
            postprocess_reel_with_ffmpeg(
                clip_paths=[temp_path],
                output_path=temp_path,
                logo_path=logo_path if logo_path and logo_path.exists() else None,
                headline_text=record.campaign_title,
                cta_text=record.offer_text,
            )
        except Exception as exc:
            logger.exception("Failed to download fal.ai video for job %s", job_id)
            temp_path.unlink(missing_ok=True)
            record.status = "failed"
            record.error = f"Failed to download generated Veo video: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )

        record.status = "completed"
        record.temp_file_path = temp_path
        notify_user_async(
            current_user.id,
            category="video_ready",
            title="🎬 Your AI Video Reel is Ready!",
            body=f"'{record.campaign_title}' is rendered in HD and ready to share on Instagram!",
            data={"screen": "MyCreations", "job_id": job_id},
            channel_id="video_renders",
        )
        return VideoJobStatusResponse(
            job_id=job_id,
            status="completed",
            download_url=f"/api/generate/video/download/{job_id}",
            optimized_prompt=record.optimized_prompt,
            voiceover_script=record.voiceover_script,
            model_used=record.model_used,
            is_demo=False,
        )

    # --- Google Gemini Omni (Interactions API) Branch ---
    if record.provider == "google_omni":
        try:
            inter = poll_omni_video_job(str(record.operation))
        except Exception as exc:
            logger.exception("Error polling Google Gemini Omni job %s", job_id)
            record.status = "failed"
            record.error = f"Polling error: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )

        st = getattr(inter, "status", "in_progress")
        if st in ("in_progress", "requires_action"):
            return VideoJobStatusResponse(
                job_id=job_id,
                status="processing",
                optimized_prompt=record.optimized_prompt,
                voiceover_script=record.voiceover_script,
                model_used=record.model_used,
                is_demo=False,
            )

        if st != "completed":
            errs = getattr(inter, "errors", None)
            record.status = "failed"
            record.error = f"Google video generation ended with status '{st}': {errs}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )

        try:
            save_omni_video_to_temp(inter, str(temp_path))
            profile = _get_user_profile(current_user.id, db)
            logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
            postprocess_reel_with_ffmpeg(
                clip_paths=[temp_path],
                output_path=temp_path,
                logo_path=logo_path if logo_path and logo_path.exists() else None,
                headline_text=record.campaign_title,
                cta_text=record.offer_text,
            )
        except Exception as exc:
            logger.exception("Failed to save Gemini Omni video for job %s", job_id)
            temp_path.unlink(missing_ok=True)
            record.status = "failed"
            record.error = f"Failed to prepare generated video: {exc}"
            return VideoJobStatusResponse(
                job_id=job_id,
                status="failed",
                error=record.error,
                model_used=record.model_used,
                is_demo=False,
            )

        record.status = "completed"
        record.temp_file_path = temp_path
        notify_user_async(
            current_user.id,
            category="video_ready",
            title="🎬 Your AI Video Reel is Ready!",
            body=f"'{record.campaign_title}' finished rendering in HD. Tap to preview & publish!",
            data={"screen": "MyCreations", "job_id": job_id},
            channel_id="video_renders",
        )
        return VideoJobStatusResponse(
            job_id=job_id,
            status="completed",
            download_url=f"/api/generate/video/download/{job_id}",
            optimized_prompt=record.optimized_prompt,
            voiceover_script=record.voiceover_script,
            model_used=record.model_used,
            is_demo=False,
        )

    # --- Direct Google GenAI / Vertex AI Veo Branch ---
    try:
        updated_op = poll_veo_video_operation(record.operation)
        record.operation = updated_op
    except Exception as exc:
        logger.exception("Error polling Google Veo operation for job %s", job_id)
        record.status = "failed"
        record.error = f"Polling error: {exc}"
        return VideoJobStatusResponse(
            job_id=job_id,
            status="failed",
            error=record.error,
            model_used=record.model_used,
            is_demo=False,
        )

    if not getattr(updated_op, "done", False):
        return VideoJobStatusResponse(
            job_id=job_id,
            status="processing",
            optimized_prompt=record.optimized_prompt,
            voiceover_script=record.voiceover_script,
            model_used=record.model_used,
            is_demo=False,
        )

    if getattr(updated_op, "error", None):
        record.status = "failed"
        record.error = str(updated_op.error)
        return VideoJobStatusResponse(
            job_id=job_id,
            status="failed",
            error=record.error,
            model_used=record.model_used,
            is_demo=False,
        )

    try:
        download_veo_video_to_temp(updated_op, str(temp_path))
        profile = _get_user_profile(current_user.id, db)
        logo_path = Path(profile.logo_path) if profile and profile.logo_path else None
        postprocess_reel_with_ffmpeg(
            clip_paths=[temp_path],
            output_path=temp_path,
            logo_path=logo_path if logo_path and logo_path.exists() else None,
            headline_text=record.campaign_title,
            cta_text=record.offer_text,
        )
    except Exception as exc:
        logger.exception("Failed to download or post-process video for job %s", job_id)
        temp_path.unlink(missing_ok=True)
        record.status = "failed"
        record.error = f"Failed to prepare generated video: {exc}"
        return VideoJobStatusResponse(
            job_id=job_id,
            status="failed",
            error=record.error,
            model_used=record.model_used,
            is_demo=False,
        )

    record.status = "completed"
    record.temp_file_path = temp_path
    notify_user_async(
        current_user.id,
        category="video_ready",
        title="🎬 Your AI Video Reel is Ready!",
        body=f"'{record.campaign_title}' finished rendering in HD. Tap to preview & publish!",
        data={"screen": "MyCreations", "job_id": job_id},
        channel_id="video_renders",
    )

    return VideoJobStatusResponse(
        job_id=job_id,
        status="completed",
        download_url=f"/api/generate/video/download/{job_id}",
        optimized_prompt=record.optimized_prompt,
        voiceover_script=record.voiceover_script,
        model_used=record.model_used,
        is_demo=False,
    )


@router.post("/video/cancel/{job_id}")
def cancel_video_generation(
    job_id: str,
    current_user: User = Depends(get_current_user),
):
    """
    Cleanly cancels an in-flight video job when the user taps Cancel/Back in the app,
    immediately releasing any active job lock and deleting any partial temp file.
    """
    with _JOBS_LOCK:
        record = _VIDEO_JOBS.get(job_id)
        if record is not None and record.user_id == current_user.id:
            record.status = "failed"
            record.error = "Cancelled by user."
            if record.temp_file_path:
                try:
                    record.temp_file_path.unlink(missing_ok=True)
                except OSError:
                    pass
            _VIDEO_JOBS.pop(job_id, None)

    _release_ai_slot(current_user.id, "video", failed=True)
    return {"cancelled": True, "job_id": job_id}


@router.get("/video/download/{job_id}")
def download_generated_video(
    job_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    with _JOBS_LOCK:
        record = _VIDEO_JOBS.get(job_id)

    if record is None or record.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video job not found.",
        )

    if record.status != "completed" or not record.temp_file_path or not record.temp_file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video file is not ready or has already been downloaded and cleaned up.",
        )

    temp_path = record.temp_file_path
    background_tasks.add_task(_delete_temp_file_and_job, job_id, temp_path)

    return FileResponse(
        path=temp_path,
        media_type="video/mp4",
        filename=f"promo_reel_{job_id[:8]}.mp4",
        headers={"Cache-Control": "no-store"},
    )
