import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import fal_client
import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def _ensure_fal_key() -> None:
    if not settings.FAL_KEY or settings.FAL_KEY == "your_fal_api_key_here":
        raise RuntimeError(
            "FAL_KEY is not configured. Set your fal.ai API key in backend/.env."
        )
    os.environ["FAL_KEY"] = settings.FAL_KEY


def generate_fal_banner_bytes(
    prompt: str,
    aspect_ratio: str = "9:16",
) -> Tuple[bytes, str]:
    """
    Generates a high-converting commercial banner via fal.ai (Ideogram v3 for crisp
    readable ad text, or FLUX Pro v1.1) and returns `(image_bytes, model_used)`.
    """
    _ensure_fal_key()
    model_id = settings.FAL_BANNER_MODEL

    if "ideogram" in model_id:
        arguments: Dict[str, Any] = {
            "prompt": prompt,
            "image_size": "portrait_16_9" if aspect_ratio == "9:16" else "square_hd",
            "rendering_speed": "BALANCED",
        }
    else:
        arguments = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "output_format": "png",
        }

    logger.info("Generating AI banner via fal.ai model=%s aspect=%s", model_id, aspect_ratio)
    result = fal_client.subscribe(model_id, arguments=arguments, with_logs=False)

    images = result.get("images") or []
    if not images or not images[0].get("url"):
        raise RuntimeError(f"fal.ai {model_id} returned no image URL.")

    image_url = images[0]["url"]
    with httpx.Client(timeout=60.0, follow_redirects=True) as http:
        resp = http.get(image_url)
        resp.raise_for_status()
        return resp.content, model_id


def start_fal_veo_video_job(
    visual_prompt: str,
    duration_seconds: int = 8,
    generate_audio: bool = True,
) -> Tuple[str, str]:
    """
    Submits an asynchronous Google Veo 3 9:16 video ad job on fal.ai (`fal-ai/veo3/fast`
    or `fal-ai/veo3`) with native synchronized speech & audio.
    Returns `(request_id, model_id)`.
    """
    _ensure_fal_key()
    model_id = settings.FAL_VIDEO_MODEL

    arguments: Dict[str, Any] = {
        "prompt": visual_prompt,
        "aspect_ratio": "9:16",
        "duration": f"{duration_seconds}s",
        "resolution": settings.VEO_RESOLUTION,
        "generate_audio": generate_audio,
    }

    logger.info("Submitting Google Veo 3 job to fal.ai model=%s duration=%ss audio=%s", model_id, duration_seconds, generate_audio)
    handler = fal_client.submit(model_id, arguments=arguments)
    return handler.request_id, model_id


def poll_fal_veo_job(model_id: str, request_id: str) -> Tuple[str, Any]:
    """
    Checks status of a fal.ai queued Veo 3 job.
    Returns `(state, result_or_none)` where state is 'processing' | 'completed' | 'failed'.
    """
    _ensure_fal_key()
    status_obj = fal_client.status(model_id, request_id, with_logs=False)

    if isinstance(status_obj, (fal_client.Queued, fal_client.InProgress)):
        return "processing", None

    if isinstance(status_obj, fal_client.Completed):
        result = fal_client.result(model_id, request_id)
        return "completed", result

    return "processing", None


def download_fal_video_to_temp(result: Dict[str, Any], destination_path: Path) -> Path:
    """
    Downloads the completed MP4 from fal.ai result URL to a temporary server path.
    """
    video_url = (result.get("video") or {}).get("url")
    if not video_url:
        raise RuntimeError(f"fal.ai result did not contain a video URL: {result}")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120.0, follow_redirects=True) as http:
        with http.stream("GET", video_url) as resp:
            resp.raise_for_status()
            with destination_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                    f.write(chunk)

    return destination_path
