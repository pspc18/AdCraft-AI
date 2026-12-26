from pathlib import Path
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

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
        "id": "uni-poster-1",
        "title": "Flash Sale Offer Poster",
        "category": "All Businesses",
        "type": "poster",
        "aspect_ratio": "9:16",
        "thumbnail_url": "https://images.unsplash.com/photo-1558655146-9f40138edfeb?w=720&q=85",
        "description": "High-contrast promotional story & feed poster for limited-time offers.",
        "default_offer": "Flat 40% Off • Limited Weekend Offer",
        "credits": 1,
    },
    {
        "id": "uni-poster-2",
        "title": "Product Launch Hero Banner",
        "category": "All Businesses",
        "type": "banner",
        "aspect_ratio": "16:9",
        "thumbnail_url": "https://images.unsplash.com/photo-1542744173-8e7e53415bb0?w=720&q=85",
        "description": "Widescreen commercial hero banner for website, Meta Ads & WhatsApp.",
        "default_offer": "New Signature Launch — Book Today",
        "credits": 1,
    },
    {
        "id": "uni-poster-3",
        "title": "Brand Spotlight Ad Card",
        "category": "All Businesses",
        "type": "poster",
        "aspect_ratio": "1:1",
        "thumbnail_url": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=720&q=85",
        "description": "Clean studio spotlight card built for Instagram & Facebook feed ads.",
        "default_offer": "Premium Quality • Direct WhatsApp Orders",
        "credits": 1,
    },
]


@router.get("/catalog")
def get_universal_samples_catalog() -> Dict[str, Any]:
    """
    Returns the 3 permanent universal 30-second 9:16 sample video ads
    (UGC + Voiceover, Host + Product Cinematic, Pure Cinematic) and
    3 sample posters/banners shown to every logged-in customer.
    """
    reels = [
        {
            "id": spec["id"],
            "title": spec["title"],
            "category": spec["category_badge"],
            "type": "video",
            "aspect_ratio": spec["aspect_ratio"],
            "duration_seconds": spec["duration_seconds"],
            "thumbnail_url": f"/api/samples/{spec['id']}.jpg",
            "sample_video_path": f"/api/samples/{spec['id']}.mp4",
            "description": spec["subtitle"],
            "default_offer": spec["offer"],
            "credits": 1,
        }
        for spec in UNIVERSAL_SAMPLES
    ]
    return {
        "reels": reels,
        "posters": UNIVERSAL_SAMPLE_POSTERS,
    }


@router.get("/{sample_id}.jpg")
def get_sample_thumbnail(sample_id: str) -> FileResponse:
    """
    Serves the crisp 9:16 JPEG thumbnail for each universal 30s sample video.
    """
    if sample_id not in UNIVERSAL_BY_ID:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample thumbnail not found.",
        )

    target = SAMPLES_DIR / f"{sample_id}.jpg"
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
    Streams playable 30s sample commercial MP4 reels with HTTP Range support for expo-video.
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
