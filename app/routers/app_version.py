import re
from typing import List, Tuple

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import AppVersionConfig
from app.schemas import AppVersionCheckResponse

router = APIRouter(prefix="/app", tags=["App Version & Updates"])

DEFAULT_PLAY_STORE_URL = "https://play.google.com/store/apps/details?id=com.promoai.studio"
DEFAULT_IOS_STORE_URL = "https://apps.apple.com/"


def parse_semver(version: str) -> Tuple[int, int, int]:
    """
    Safely parses version strings like '1.0.0', 'v1.2.10', '2.1' into a 3-tuple of ints
    so SemVer comparisons (`1.10.0 > 1.2.0`) are always accurate.
    """
    cleaned = re.sub(r"^[^0-9]*", "", (version or "").strip())
    nums = [int(x) for x in re.findall(r"\d+", cleaned)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def split_release_notes(raw: str) -> List[str]:
    lines: List[str] = []
    for line in (raw or "").splitlines():
        cleaned = line.strip().lstrip("•-* ").strip()
        if cleaned:
            lines.append(cleaned)
    return lines[:8]


def get_or_create_app_version_config(db: Session, platform: str = "android") -> AppVersionConfig:
    plat = "ios" if (platform or "").strip().lower() == "ios" else "android"
    row = (
        db.query(AppVersionConfig)
        .filter(AppVersionConfig.platform == plat)
        .first()
    )
    if row is None:
        row = AppVersionConfig(
            platform=plat,
            latest_version="1.0.0",
            latest_version_code=1,
            min_supported_version="1.0.0",
            force_update=False,
            is_active=True,
            update_title="New Update Available!",
            update_message=(
                "A newer version of AdCraft AI Studio is ready with fresh AI creative styles, "
                "Instagram Carousel posting, and faster performance."
            ),
            release_notes=(
                "Fresh AI Creative Styles with zero-repeat protection\n"
                "Instagram Multi-Image Carousel (2/2, 4/4) posting\n"
                "Faster renders & smoother experience"
            ),
            store_url=DEFAULT_IOS_STORE_URL if plat == "ios" else DEFAULT_PLAY_STORE_URL,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


@router.get("/version-check", response_model=AppVersionCheckResponse)
def check_app_version(
    platform: str = Query(default="android"),
    current_version: str = Query(default="1.0.0"),
    current_version_code: int = Query(default=1, ge=0),
    db: Session = Depends(get_db),
) -> AppVersionCheckResponse:
    """
    Public lightweight endpoint called by the mobile app on launch & resume to check
    whether a newer version is available, whether the update is mandatory (Force Update)
    or skippable (Update Later), and which Play Store / App Store URL to redirect to.
    """
    cfg = get_or_create_app_version_config(db, platform)

    cur_sem = parse_semver(current_version)
    latest_sem = parse_semver(cfg.latest_version)
    min_sem = parse_semver(cfg.min_supported_version)

    version_behind = latest_sem > cur_sem
    code_behind = (
        latest_sem == cur_sem
        and current_version_code > 0
        and int(cfg.latest_version_code or 1) > int(current_version_code)
    )
    below_min = cur_sem < min_sem

    update_available = bool(cfg.is_active and (version_behind or code_behind or below_min))
    force_update = bool(update_available and (cfg.force_update or below_min))

    return AppVersionCheckResponse(
        platform=cfg.platform,
        current_version=current_version.strip() or "1.0.0",
        current_version_code=current_version_code,
        latest_version=cfg.latest_version,
        latest_version_code=int(cfg.latest_version_code or 1),
        min_supported_version=cfg.min_supported_version,
        update_available=update_available,
        force_update=force_update,
        is_active=bool(cfg.is_active),
        update_title=cfg.update_title or "New Update Available!",
        update_message=cfg.update_message or "",
        release_notes=split_release_notes(cfg.release_notes or ""),
        store_url=(cfg.store_url or DEFAULT_PLAY_STORE_URL).strip(),
        updated_at=cfg.updated_at,
    )
