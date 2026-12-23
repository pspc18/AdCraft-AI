from pathlib import Path
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from app.config import get_settings
from app.services.demo_media_service import render_demo_reel_mp4

router = APIRouter(prefix="/samples", tags=["Sample Reels"])
settings = get_settings()

SAMPLES_DIR = settings.STORAGE_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SPECS = {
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


@router.get("/{sample_id}.mp4")
def stream_sample_reel(sample_id: str) -> FileResponse:
    """
    Streams playable sample commercial MP4 reels with HTTP Range support for expo-video.
    Falls back to generating a cached branded sample reel if not already on disk.
    """
    if sample_id not in SAMPLE_SPECS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample reel not found.",
        )

    target = SAMPLES_DIR / f"{sample_id}.mp4"
    if not target.exists():
        # If fashion_sale.mp4 is present, reuse or render specific sample once and cache
        spec = SAMPLE_SPECS[sample_id]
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
    )
