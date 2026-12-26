import subprocess
from pathlib import Path
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse
import imageio_ffmpeg

from app.config import get_settings
from app.services.demo_media_service import render_demo_reel_mp4
from app.services.sample_studio_builder import (
    UNIVERSAL_SAMPLES,
    ensure_universal_samples,
)

router = APIRouter(prefix="/samples", tags=["Sample Reels"])
settings = get_settings()

SAMPLES_DIR = settings.STORAGE_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

UNIVERSAL_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in UNIVERSAL_SAMPLES}

LEGACY_SAMPLE_SPECS = {
    "fashion_sale": {
        "title": "Winter Summer Sale",
        "offer": "Flat 50% Off on All Collections",
        "script": "Winter summer sale aa gaya hai! Paayein flat 50 percent off sabhi collections par. Aaj hi store visit karein!",
        "lang": "Hinglish",
    },
    "cafe_promo": {
        "title": "Artisan Coffee & Combos",
        "offer": "Buy 1 Get 1 Free Signature Lattes",
        "script": "Freshly brewed artisan coffee aur warm croissants — aaj hi paayein Buy 1 Get 1 Free sirf hamare cafe par!",
        "lang": "Hinglish",
    },
    "beauty_glow": {
        "title": "Luxury Spa Glow Package",
        "offer": "Flat 35% Off HydraFacial + Hair Spa",
        "script": "Apne weekend ko banayein special! Flat 35 percent off luxury HydraFacial aur Hair Spa par. Slot book karein aaj hi!",
        "lang": "Hinglish",
    },
    "brand_launch": {
        "title": "Grand Brand Showcase",
        "offer": "Flat 25% Inaugural Offer This Week",
        "script": "Discover studio-grade quality at unbeatable launch prices! Enjoy flat 25 percent off this week only.",
        "lang": "English",
    },
}

UNIVERSAL_SAMPLE_POSTERS: List[Dict[str, Any]] = [
    {
        "id": "sample_poster_1",
        "title": "Grand Season Sale Poster",
        "category": "9:16 Story & Reel Poster",
        "type": "poster",
        "aspect_ratio": "9:16",
        "thumbnail_url": "/api/samples/sample_poster_1.png",
        "description": "Luxury vertical promotional poster created with Google Gemini AI.",
        "default_offer": "Flat 40% Off • Limited Weekend",
        "credits": 1,
    },
    {
        "id": "sample_poster_2",
        "title": "Product Launch Hero Banner",
        "category": "16:9 Website & Ad Banner",
        "type": "banner",
        "aspect_ratio": "16:9",
        "thumbnail_url": "/api/samples/sample_poster_2.png",
        "description": "Widescreen commercial hero banner for website, Meta Ads & YouTube.",
        "default_offer": "Up to 30% Off Launch Offer",
        "credits": 1,
    },
    {
        "id": "sample_poster_3",
        "title": "Signature Craft Ad Card",
        "category": "1:1 Instagram & FB Post",
        "type": "poster",
        "aspect_ratio": "1:1",
        "thumbnail_url": "/api/samples/sample_poster_3.png",
        "description": "Magazine-grade square social feed creative built for instant engagement.",
        "default_offer": "Buy 1 Get 1 Free • Order Today",
        "credits": 1,
    },
]

ALLOWED_POSTER_IDS = {p["id"] for p in UNIVERSAL_SAMPLE_POSTERS}


def _file_version_tag(path: Path) -> str:
    try:
        if path.exists():
            return str(int(path.stat().st_mtime))
    except OSError:
        pass
    return "v2"


def _sync_thumb_from_video(mp4_path: Path, jpg_path: Path) -> None:
    """
    Guarantees the card thumbnail is ALWAYS an authentic frame extracted from the actual MP4 video.
    """
    if not mp4_path.exists():
        return
    try:
        needs_extract = (not jpg_path.exists()) or (
            jpg_path.stat().st_mtime + 2 < mp4_path.stat().st_mtime
        )
        if needs_extract:
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    "2.0",
                    "-i",
                    str(mp4_path),
                    "-vframes",
                    "1",
                    "-q:v",
                    "2",
                    str(jpg_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
    except Exception:
        pass


@router.get("/catalog")
def get_universal_samples_catalog() -> Dict[str, Any]:
    """
    Returns the 3 permanent Gemini-generated 30-second 9:16 sample video ads
    (UGC + Voiceover, Host + Product Cinematic, Pure Cinematic) and
    3 permanent Gemini-generated sample posters/banners shown to every customer.
    """
    reels = []
    for spec in UNIVERSAL_SAMPLES:
        mp4_path = SAMPLES_DIR / f"{spec['id']}.mp4"
        jpg_path = SAMPLES_DIR / f"{spec['id']}.jpg"
        _sync_thumb_from_video(mp4_path, jpg_path)
        ver = _file_version_tag(mp4_path)
        reels.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "category": spec["category_badge"],
                "type": "video",
                "aspect_ratio": spec["aspect_ratio"],
                "duration_seconds": spec["duration_seconds"],
                "thumbnail_url": f"/api/samples/{spec['id']}.jpg?v={ver}",
                "sample_video_path": f"/api/samples/{spec['id']}.mp4?v={ver}",
                "description": spec["subtitle"],
                "default_offer": spec["offer"],
                "credits": 1,
            }
        )

    posters = []
    for p in UNIVERSAL_SAMPLE_POSTERS:
        p_path = SAMPLES_DIR / f"{p['id']}.png"
        p_ver = _file_version_tag(p_path)
        posters.append({**p, "thumbnail_url": f"/api/samples/{p['id']}.png?v={p_ver}"})

    return {
        "reels": reels,
        "posters": posters,
    }


@router.get("/{sample_id}.png")
def get_sample_poster_image(sample_id: str) -> FileResponse:
    """
    Serves the permanently cached Gemini-generated sample poster/banner PNG artwork.
    """
    if sample_id not in ALLOWED_POSTER_IDS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample poster not found.",
        )

    target = SAMPLES_DIR / f"{sample_id}.png"
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample poster artwork not ready yet.",
        )

    return FileResponse(
        path=target,
        media_type="image/png",
        filename=f"{sample_id}.png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/{sample_id}.jpg")
def get_sample_thumbnail(sample_id: str) -> FileResponse:
    """
    Serves the crisp 9:16 JPEG thumbnail extracted from each Gemini 30s sample video.
    """
    if sample_id not in UNIVERSAL_BY_ID:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample thumbnail not found.",
        )

    target = SAMPLES_DIR / f"{sample_id}.jpg"
    mp4_path = SAMPLES_DIR / f"{sample_id}.mp4"
    _sync_thumb_from_video(mp4_path, target)
    if not target.exists():
        ensure_universal_samples(SAMPLES_DIR, force=False)

    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample thumbnail unavailable.",
        )

    return FileResponse(
        path=target,
        media_type="image/jpeg",
        filename=f"{sample_id}.jpg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/{sample_id}.mp4")
def stream_sample_reel(sample_id: str) -> FileResponse:
    """
    Streams playable 30s Gemini AI sample commercial MP4 reels with HTTP Range support for expo-video.
    """
    if sample_id in UNIVERSAL_BY_ID:
        target = SAMPLES_DIR / f"{sample_id}.mp4"
        if not target.exists():
            ensure_universal_samples(SAMPLES_DIR, force=False)
        return FileResponse(
            path=target,
            media_type="video/mp4",
            filename=f"{sample_id}.mp4",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    if sample_id not in LEGACY_SAMPLE_SPECS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample reel not found.",
        )

    target = SAMPLES_DIR / f"{sample_id}.mp4"
    if not target.exists():
        spec = LEGACY_SAMPLE_SPECS[sample_id]
        render_demo_reel_mp4(
            destination_path=target,
            profile=None,
            campaign_title=spec["title"],
            offer_text=spec["offer"],
            voiceover_script=spec["script"],
            language=spec["lang"],
        )

    return FileResponse(
        path=target,
        media_type="video/mp4",
        filename=f"{sample_id}.mp4",
        headers={"Cache-Control": "public, max-age=86400"},
    )
