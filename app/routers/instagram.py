import html
import json
import logging
import secrets
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlparse

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import InstagramConnection, User
from app.schemas import (
    InstagramConnectRequest,
    InstagramOAuthStartResponse,
    InstagramPublishResponse,
    InstagramStatusResponse,
)
from app.services.fcm_service import notify_user_async
from app.services.instagram_service import (
    build_meta_oauth_url,
    convert_to_instagram_jpeg,
    exchange_meta_oauth_code,
    publish_carousel_post,
    publish_image_post,
    publish_reel_resumable,
    verify_instagram_credentials,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/instagram", tags=["Instagram Graph API"])
settings = get_settings()

# Short-lived single-use OAuth CSRF state -> (user_id, redirect_uri, return_url, created_ts)
_OAUTH_STATES: Dict[str, Tuple[int, str, Optional[str], float]] = {}
_OAUTH_LOCK = Lock()
_OAUTH_STATE_TTL = 600.0


def _sanitize_return_url(return_url: Optional[str]) -> Optional[str]:
    if not return_url:
        return None
    cleaned = return_url.strip()
    allowed_prefixes = ("exp://", "exps://", "adcraftai://", "promoai://", "https://")
    if any(cleaned.startswith(p) for p in allowed_prefixes):
        return cleaned
    return None


def _is_oauth_configured() -> bool:
    return bool(settings.META_APP_ID.strip() and settings.META_APP_SECRET.strip())


def _resolve_oauth_redirect_uri(request: Request) -> str:
    explicit = settings.META_REDIRECT_URI.strip()
    if explicit:
        return explicit
    pub = settings.PUBLIC_BASE_URL.strip().rstrip("/")
    if pub.startswith("https://"):
        return f"{pub}{settings.API_V1_PREFIX}/instagram/oauth/callback"
    base = str(request.base_url).rstrip("/")
    return f"{base}{settings.API_V1_PREFIX}/instagram/oauth/callback"


def _render_oauth_result_html(
    success: bool,
    title: str,
    subtitle: str,
    app_return_url: Optional[str] = None,
) -> str:
    accent = "#10B981" if success else "#F43F5E"
    badge = "CONNECTED" if success else "ACTION NEEDED"
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    safe_return = html.escape(app_return_url, quote=True) if app_return_url else ""
    js_return = json.dumps(app_return_url or "").replace("</", "<\\/")

    if app_return_url:
        auto_redirect_script = f"""<script>
  (function() {{
    var returnUrl = {js_return};
    if (returnUrl) {{
      setTimeout(function() {{
        window.location.href = returnUrl;
      }}, 80);
    }}
    setTimeout(function() {{
      try {{ window.close(); }} catch (e) {{}}
    }}, 900);
  }})();
</script>"""
        return_btn_html = (
            f'<a id="return-app-btn" class="btn" href="{safe_return}">Return to AdCraft AI Studio</a>'
            '<div class="hint" style="margin-top:12px;">Closing automatically... If still open, tap <strong>&times;</strong> at top-left — your Instagram is connected!</div>'
        )
    else:
        auto_redirect_script = ""
        return_btn_html = '<div class="hint">Switch back to the <strong>AdCraft AI</strong> mobile app — your Instagram status updates automatically!</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title} — AdCraft AI</title>
  <style>
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: #070812; color: #F8FAFC; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      width: 100%; max-width: 400px; background: #101325;
      border: 1.5px solid {accent}; border-radius: 22px; padding: 28px 22px;
      text-align: center; box-shadow: 0 20px 50px rgba(0,0,0,0.45);
    }}
    .pill {{
      display: inline-block; padding: 5px 12px; border-radius: 999px;
      background: rgba(255,255,255,0.08); color: {accent};
      font-weight: 700; font-size: 11px; letter-spacing: 1px; margin-bottom: 14px;
    }}
    h1 {{ font-size: 21px; margin: 0 0 10px; }}
    p {{ font-size: 14px; line-height: 1.55; color: #CBD5E1; margin: 0 0 22px; }}
    .btn {{
      display: block; width: 100%; box-sizing: border-box; text-decoration: none;
      background: linear-gradient(90deg, #F58529, #DD2A7B, #8134AF);
      color: #FFFFFF; font-weight: 700; font-size: 15px;
      padding: 14px 18px; border-radius: 14px;
    }}
    .hint {{
      font-size: 12px; color: #94A3B8; background: rgba(255,255,255,0.05);
      border-radius: 12px; padding: 12px;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="pill">{badge}</div>
    <h1>{safe_title}</h1>
    <p>{safe_sub}</p>
    {return_btn_html}
  </div>
  {auto_redirect_script}
</body>
</html>"""


def _build_app_return_html(
    return_url: Optional[str],
    success: bool,
    title: str,
    subtitle: str,
    params: Dict[str, str],
    status_code: int = 200,
) -> HTMLResponse:
    target = None
    if return_url:
        sep = "&" if "?" in return_url else "?"
        target = f"{return_url}{sep}{urlencode(params)}"
    return HTMLResponse(
        content=_render_oauth_result_html(success, title, subtitle, app_return_url=target),
        status_code=status_code,
    )


def _resolve_credentials(user_id: int, db: Session) -> Tuple[Optional[str], Optional[str], Optional[InstagramConnection], str]:
    conn = (
        db.query(InstagramConnection)
        .filter(InstagramConnection.user_id == user_id)
        .first()
    )
    if conn and conn.ig_user_id and conn.access_token:
        return conn.ig_user_id, conn.access_token, conn, "account"

    if settings.INSTAGRAM_ACCOUNT_ID.strip() and settings.INSTAGRAM_ACCESS_TOKEN.strip():
        return (
            settings.INSTAGRAM_ACCOUNT_ID.strip(),
            settings.INSTAGRAM_ACCESS_TOKEN.strip(),
            None,
            "env",
        )

    return None, None, None, "none"


def _resolve_public_https_base(request: Optional[Request] = None) -> str:
    """
    Resolves a publicly reachable HTTPS origin for Instagram's image crawler:
      1. Explicit `PUBLIC_BASE_URL` (if https://)
      2. Origin of `META_REDIRECT_URI` (e.g. https://aicraft.rusoft.in)
      3. Reverse-proxy `X-Forwarded-Proto: https` + `Host` or `request.base_url`
    """
    pub = (settings.PUBLIC_BASE_URL or "").strip().rstrip("/")
    if pub.startswith("https://"):
        return pub
    redir = (settings.META_REDIRECT_URI or "").strip()
    if redir.startswith("https://"):
        parsed = urlparse(redir)
        if parsed.scheme == "https" and parsed.netloc:
            return f"https://{parsed.netloc}"
    if request is not None:
        fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        fwd_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
        if fwd_proto == "https" and fwd_host and "localhost" not in fwd_host and "127.0.0.1" not in fwd_host:
            return f"https://{fwd_host}"
        base = str(request.base_url).rstrip("/")
        if base.startswith("https://"):
            return base
    return ""


def _is_image_hosting_ready(request: Optional[Request] = None) -> bool:
    return bool(_resolve_public_https_base(request)) or bool(settings.IMGBB_API_KEY.strip())


@router.get("/status", response_model=InstagramStatusResponse)
def get_instagram_status(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InstagramStatusResponse:
    ig_id, token, conn, source = _resolve_credentials(current_user.id, db)
    redirect_uri = _resolve_oauth_redirect_uri(request)
    if not ig_id or not token:
        return InstagramStatusResponse(
            connected=False,
            image_hosting_ready=_is_image_hosting_ready(request),
            oauth_configured=_is_oauth_configured(),
            redirect_uri=redirect_uri,
            source="none",
        )

    return InstagramStatusResponse(
        connected=True,
        ig_user_id=ig_id,
        username=conn.username if conn else "env-account",
        name=conn.name if conn else "Instagram Business",
        profile_picture_url=conn.profile_picture_url if conn else "",
        image_hosting_ready=_is_image_hosting_ready(request),
        oauth_configured=_is_oauth_configured(),
        redirect_uri=redirect_uri,
        source="account" if source == "account" else "env",
    )


@router.get("/oauth/start", response_model=InstagramOAuthStartResponse)
def start_instagram_oauth(
    request: Request,
    return_url: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
) -> InstagramOAuthStartResponse:
    """
    Generates a 1-click Meta Unified Login OAuth URL for the currently signed-in
    user so they can connect Instagram inside an in-app auth browser session —
    no tokens or IDs needed!
    """
    if not _is_oauth_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Meta Unified Login is not configured on this server (META_APP_ID / META_APP_SECRET missing).",
        )

    redirect_uri = _resolve_oauth_redirect_uri(request)
    safe_return_url = _sanitize_return_url(return_url)
    state = secrets.token_urlsafe(24)
    now = time.monotonic()
    with _OAUTH_LOCK:
        # Clean expired states
        expired = [k for k, (_, _, _, ts) in _OAUTH_STATES.items() if now - ts > _OAUTH_STATE_TTL]
        for k in expired:
            _OAUTH_STATES.pop(k, None)
        _OAUTH_STATES[state] = (current_user.id, redirect_uri, safe_return_url, now)

    auth_url = build_meta_oauth_url(redirect_uri=redirect_uri, state=state)
    return InstagramOAuthStartResponse(
        auth_url=auth_url,
        redirect_uri=redirect_uri,
        configured=True,
    )


@router.get("/oauth/callback", response_class=HTMLResponse)
def instagram_oauth_callback(
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    error_description: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """
    Redirect target from Meta Unified Login. Exchanges the authorization code
    for a never-expiring System-User Access Token, resolves the user's
    Instagram Business/Creator account, stores it in SQLite, and redirects
    straight back into the mobile app to auto-close the in-app browser sheet.
    """
    entry = None
    if state:
        with _OAUTH_LOCK:
            entry = _OAUTH_STATES.pop(state, None)

    return_url: Optional[str] = entry[2] if entry else None

    if error:
        err_msg = error_description or error
        return _build_app_return_html(
            return_url,
            False,
            "Instagram Login Cancelled",
            err_msg,
            {"status": "error", "message": err_msg},
            status_code=200,
        )

    if not code or not state:
        err_msg = "Meta did not return an authorization code. Please try connecting again from the app."
        return _build_app_return_html(
            return_url,
            False,
            "Missing Authorization Code",
            err_msg,
            {"status": "error", "message": err_msg},
            status_code=400,
        )

    if not entry:
        return HTMLResponse(
            content=_render_oauth_result_html(
                False,
                "Login Session Expired",
                "This Instagram login link expired or was already used. Tap 'Connect Instagram Account' in the app again.",
            ),
            status_code=400,
        )

    user_id, redirect_uri, return_url, created_ts = entry
    if time.monotonic() - created_ts > _OAUTH_STATE_TTL:
        err_msg = "Login session expired. Please tap Connect Instagram again."
        return _build_app_return_html(
            return_url,
            False,
            "Login Session Expired",
            err_msg,
            {"status": "error", "message": err_msg},
            status_code=400,
        )

    try:
        access_token = exchange_meta_oauth_code(code=code, redirect_uri=redirect_uri)
        info = verify_instagram_credentials(access_token=access_token)
    except Exception as exc:
        logger.exception("Instagram OAuth callback failed for user %s", user_id)
        return _build_app_return_html(
            return_url,
            False,
            "Could Not Connect Instagram",
            str(exc),
            {"status": "error", "message": str(exc)},
            status_code=400,
        )

    conn = (
        db.query(InstagramConnection)
        .filter(InstagramConnection.user_id == user_id)
        .first()
    )
    if conn is None:
        conn = InstagramConnection(
            user_id=user_id,
            ig_user_id=info["ig_user_id"],
            access_token=access_token,
            username=info["username"],
            name=info["name"],
            profile_picture_url=info["profile_picture_url"],
        )
        db.add(conn)
    else:
        conn.ig_user_id = info["ig_user_id"]
        conn.access_token = access_token
        conn.username = info["username"]
        conn.name = info["name"]
        conn.profile_picture_url = info["profile_picture_url"]

    db.commit()

    handle = f"@{info['username']}" if info.get("username") else info["ig_user_id"]
    notify_user_async(
        user_id,
        category="instagram_connected",
        title="🔗 Instagram Connected!",
        body=f"{handle} is now linked for 1-tap Reels/Poster publishing & AI Auto-Pilot.",
        data={"screen": "Profile", "username": info.get("username") or ""},
        channel_id="instagram_publish",
    )
    return _build_app_return_html(
        return_url,
        True,
        f"Connected {handle}!",
        "Your Instagram Business account is now linked to AdCraft AI Studio. You can publish AI Reels & Banners in 1 tap.",
        {
            "status": "success",
            "username": info.get("username") or "",
            "ig_user_id": info["ig_user_id"],
        },
        status_code=200,
    )


@router.post("/connect", response_model=InstagramStatusResponse)
def connect_instagram_account(
    payload: InstagramConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InstagramStatusResponse:
    try:
        info = verify_instagram_credentials(
            access_token=payload.access_token,
            ig_user_id=payload.ig_user_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    conn = (
        db.query(InstagramConnection)
        .filter(InstagramConnection.user_id == current_user.id)
        .first()
    )
    if conn is None:
        conn = InstagramConnection(
            user_id=current_user.id,
            ig_user_id=info["ig_user_id"],
            access_token=payload.access_token.strip(),
            username=info["username"],
            name=info["name"],
            profile_picture_url=info["profile_picture_url"],
        )
        db.add(conn)
    else:
        conn.ig_user_id = info["ig_user_id"]
        conn.access_token = payload.access_token.strip()
        conn.username = info["username"]
        conn.name = info["name"]
        conn.profile_picture_url = info["profile_picture_url"]

    db.commit()
    db.refresh(conn)

    handle = f"@{conn.username}" if conn.username else conn.ig_user_id
    notify_user_async(
        current_user.id,
        category="instagram_connected",
        title="🔗 Instagram Connected!",
        body=f"{handle} is now linked for 1-tap Reels/Poster publishing & AI Auto-Pilot.",
        data={"screen": "Profile", "username": conn.username or ""},
        channel_id="instagram_publish",
    )

    return InstagramStatusResponse(
        connected=True,
        ig_user_id=conn.ig_user_id,
        username=conn.username,
        name=conn.name,
        profile_picture_url=conn.profile_picture_url,
        image_hosting_ready=_is_image_hosting_ready(),
        oauth_configured=_is_oauth_configured(),
        source="account",
    )


@router.delete("/disconnect")
def disconnect_instagram_account(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conn = (
        db.query(InstagramConnection)
        .filter(InstagramConnection.user_id == current_user.id)
        .first()
    )
    if conn is not None:
        db.delete(conn)
        db.commit()
    return {"disconnected": True}


@router.api_route("/temp/{filename}", methods=["GET", "HEAD"])
def serve_temp_instagram_image(filename: str, request: Request):
    """
    Temporary public endpoint used ONLY while Meta's crawler fetches an image
    during single-image or Carousel publishing. Supports both GET and HEAD with
    explicit Content-Length & image/jpeg headers required by Meta's media fetcher.
    """
    safe_name = Path(filename).name
    target = settings.TEMP_IG_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Temporary file expired.")
    size = target.stat().st_size
    headers = {
        "Content-Length": str(size),
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=300",
    }
    if request.method == "HEAD":
        return Response(status_code=200, media_type="image/jpeg", headers=headers)
    return FileResponse(path=target, media_type="image/jpeg", headers=headers)


@router.post("/publish", response_model=InstagramPublishResponse)
async def publish_to_instagram(
    request: Request,
    file: UploadFile = File(...),
    media_kind: str = Form("image"),      # "video" | "image"
    placement: str = Form("FEED"),        # "REELS" | "FEED" | "STORIES"
    caption: str = Form(""),
    share_to_feed: bool = Form(True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InstagramPublishResponse:
    """
    Receives the user's locally stored AI Video Reel or Banner/Poster from the
    mobile device, publishes it directly to their connected Instagram Business/Creator
    account via Meta Graph API, and immediately deletes temporary server files.
    """
    ig_user_id, access_token, ig_conn, _ = _resolve_credentials(current_user.id, db)
    ig_handle = f"@{ig_conn.username}" if ig_conn and ig_conn.username else "your Instagram"
    if not ig_user_id or not access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Instagram account not connected. Connect your Instagram Graph API token in Profile -> Instagram Settings first.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded media file is empty.",
        )

    token_id = uuid.uuid4().hex
    is_video = media_kind.lower() == "video" or placement.upper() == "REELS"
    ext = ".mp4" if is_video else ".png"
    raw_path = settings.TEMP_IG_DIR / f"{token_id}{ext}"
    jpg_path = settings.TEMP_IG_DIR / f"{token_id}.jpg"

    try:
        raw_path.write_bytes(raw_bytes)

        if is_video:
            # Run blocking Meta Graph API upload in threadpool so Uvicorn stays 100% responsive
            media_id, permalink = await run_in_threadpool(
                publish_reel_resumable,
                ig_user_id=ig_user_id,
                access_token=access_token,
                video_path=raw_path,
                caption=caption,
                share_to_feed=share_to_feed,
            )
            notify_user_async(
                current_user.id,
                category="instagram_published",
                title="🚀 Reel Live on Instagram!",
                body=f"Your AI Reel is now published on {ig_handle}. Tap to view your creations!",
                data={"screen": "MyCreations", "permalink": permalink or "", "placement": "REELS"},
                channel_id="social_publish",
            )
            return InstagramPublishResponse(
                success=True,
                instagram_media_id=media_id,
                permalink=permalink,
                placement="REELS",
                slide_count=1,
                message="Reel published live on Instagram!",
            )

        target_placement = "STORIES" if placement.upper() == "STORIES" else "FEED"
        await run_in_threadpool(
            convert_to_instagram_jpeg,
            raw_path,
            jpg_path,
            enforce_feed_ratio=(target_placement == "FEED"),
        )
        pub_base = _resolve_public_https_base(request)
        public_temp_url = (
            f"{pub_base}{settings.API_V1_PREFIX}/instagram/temp/{jpg_path.name}"
            if pub_base.startswith("https://")
            else None
        )

        # CRITICAL: Run blocking Meta requests.post() in worker threadpool so Uvicorn's
        # event loop stays free to serve GET/HEAD `/api/instagram/temp/{jpg}` to Meta's crawler!
        media_id, permalink = await run_in_threadpool(
            publish_image_post,
            ig_user_id=ig_user_id,
            access_token=access_token,
            jpg_path=jpg_path,
            caption=caption,
            placement=target_placement,
            public_temp_url=public_temp_url,
        )
        notify_user_async(
            current_user.id,
            category="instagram_published",
            title=f"🚀 Live on Instagram {target_placement.title()}!",
            body=f"Your AI creative is now live on {ig_handle}. Keep your momentum going!",
            data={"screen": "MyCreations", "permalink": permalink or "", "placement": target_placement},
            channel_id="social_publish",
        )
        return InstagramPublishResponse(
            success=True,
            instagram_media_id=media_id,
            permalink=permalink,
            placement=target_placement,
            slide_count=1,
            message=f"Published to Instagram {target_placement.title()}!",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Instagram publish failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    finally:
        raw_path.unlink(missing_ok=True)
        jpg_path.unlink(missing_ok=True)


@router.post("/publish-carousel", response_model=InstagramPublishResponse)
async def publish_carousel_to_instagram(
    request: Request,
    files: List[UploadFile] = File(...),
    caption: str = Form(""),
    aspect_mode: str = Form("4:5"),  # "4:5" (1080x1350) | "1:1" (1080x1080)
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InstagramPublishResponse:
    """
    Publishes a bulk multi-image Instagram Carousel (2/2, 3/3, 4/4 ... up to 10/10 swipeable
    slides) directly to the user's connected Instagram Business/Creator account via Meta Graph API.
    Automatically normalizes every slide to crisp uniform 4:5 (1080x1350) or 1:1 (1080x1080) JPEG
    so mixed poster/banner dimensions publish seamlessly with zero aspect-ratio errors.
    """
    ig_user_id, access_token, ig_conn, _ = _resolve_credentials(current_user.id, db)
    ig_handle = f"@{ig_conn.username}" if ig_conn and ig_conn.username else "your Instagram"
    if not ig_user_id or not access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Instagram account not connected. Connect Instagram in Profile first.",
        )

    if len(files) < 2 or len(files) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Select between 2 and 10 images for an Instagram Carousel post (e.g. 2/2 or 4/4).",
        )

    target_size = (1080, 1080) if aspect_mode.strip() == "1:1" else (1080, 1350)
    pub_base = _resolve_public_https_base(request)
    batch_id = uuid.uuid4().hex[:12]

    temp_files: List[Path] = []
    jpg_paths: List[Path] = []
    public_urls: List[Optional[str]] = []

    try:
        for idx, upload in enumerate(files):
            raw_bytes = await upload.read()
            if not raw_bytes:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Slide {idx + 1} image file is empty.",
                )
            raw_path = settings.TEMP_IG_DIR / f"car_{batch_id}_{idx}_raw.png"
            jpg_path = settings.TEMP_IG_DIR / f"car_{batch_id}_{idx}.jpg"
            temp_files.extend([raw_path, jpg_path])
            raw_path.write_bytes(raw_bytes)
            await run_in_threadpool(
                convert_to_instagram_jpeg,
                raw_path,
                jpg_path,
                target_size=target_size,
            )
            jpg_paths.append(jpg_path)
            public_urls.append(
                f"{pub_base}{settings.API_V1_PREFIX}/instagram/temp/{jpg_path.name}"
                if pub_base.startswith("https://")
                else None
            )

        # CRITICAL: Run blocking Meta Carousel publish in threadpool so Uvicorn serves
        # all `/api/instagram/temp/car_*.jpg` slides concurrently to Meta's crawler!
        media_id, permalink = await run_in_threadpool(
            publish_carousel_post,
            ig_user_id=ig_user_id,
            access_token=access_token,
            jpg_paths=jpg_paths,
            caption=caption,
            public_temp_urls=public_urls,
        )
        n = len(jpg_paths)
        notify_user_async(
            current_user.id,
            category="instagram_published",
            title=f"🚀 Carousel ({n}/{n}) Live on Instagram!",
            body=f"Your {n}-slide swipeable Carousel post is now live on {ig_handle}.",
            data={"screen": "MyCreations", "permalink": permalink or "", "placement": "CAROUSEL", "slide_count": n},
            channel_id="instagram_publish",
        )
        return InstagramPublishResponse(
            success=True,
            instagram_media_id=media_id,
            permalink=permalink,
            placement="CAROUSEL",
            slide_count=n,
            message=f"Carousel ({n}/{n} slides) published live on Instagram!",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Instagram carousel publish failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    finally:
        for f in temp_files:
            f.unlink(missing_ok=True)
