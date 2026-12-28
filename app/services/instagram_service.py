import base64
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import requests
from PIL import Image, ImageFilter, ImageOps

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

GRAPH_BASE = "https://graph.facebook.com"
RUPLOAD_BASE = "https://rupload.facebook.com/ig-api-upload"


def _graph_url(path: str) -> str:
    ver = settings.INSTAGRAM_GRAPH_VERSION.strip() or "v22.0"
    cleaned = path.lstrip("/")
    return f"{GRAPH_BASE}/{ver}/{cleaned}"


def _extract_meta_error(resp: requests.Response) -> str:
    try:
        data = resp.json()
        err = data.get("error", {})
        if isinstance(err, dict):
            msg = err.get("error_user_msg") or err.get("message") or str(data)
            code = err.get("code")
            subcode = err.get("error_subcode")
            suffix = f" (code {code}" + (f"/{subcode})" if subcode else ")") if code else ""
            return f"{msg}{suffix}"
    except Exception:
        pass
    return resp.text[:300] or f"HTTP {resp.status_code}"


def build_meta_oauth_url(redirect_uri: str, state: str) -> str:
    """
    Builds the official Meta Unified Login (Facebook Login for Business) OAuth URL.
    When `META_LOGIN_CONFIG_ID` is set, Meta issues a System-User Access Token (SUAT)
    with `instagram_basic` + `instagram_content_publish` that never expires!
    """
    app_id = settings.META_APP_ID.strip()
    if not app_id:
        raise RuntimeError("META_APP_ID is not configured on the backend.")

    config_id = settings.META_LOGIN_CONFIG_ID.strip()
    if config_id:
        params: Dict[str, str] = {
            "client_id": app_id,
            "config_id": config_id,
            "display": "page",
            "override_default_response_type": "true",
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "state": state,
        }
        return f"https://www.facebook.com/dialog/oauth?{urlencode(params)}"

    ver = settings.INSTAGRAM_GRAPH_VERSION.strip() or "v22.0"
    params = {
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "response_type": "code",
        "scope": "instagram_basic,instagram_content_publish,pages_show_list,pages_read_engagement",
    }
    return f"https://www.facebook.com/{ver}/dialog/oauth?{urlencode(params)}"


def exchange_meta_oauth_code(code: str, redirect_uri: str) -> str:
    """
    Exchanges the OAuth authorization `code` from Meta's callback into an active
    Access Token (System-User Access Token for Unified Login configurations).
    """
    app_id = settings.META_APP_ID.strip()
    app_secret = settings.META_APP_SECRET.strip()
    if not app_id or not app_secret:
        raise RuntimeError("META_APP_ID and META_APP_SECRET must be configured on the backend.")

    params = {
        "client_id": app_id,
        "client_secret": app_secret,
        "redirect_uri": redirect_uri,
        "code": code.strip(),
    }
    resp = requests.get(_graph_url("oauth/access_token"), params=params, timeout=25)
    if not resp.ok:
        # Some Unified Login SUAT configs omit redirect_uri during code exchange
        fallback_resp = requests.get(
            _graph_url("oauth/access_token"),
            params={
                "client_id": app_id,
                "client_secret": app_secret,
                "code": code.strip(),
            },
            timeout=25,
        )
        if fallback_resp.ok:
            resp = fallback_resp
        else:
            raise RuntimeError(f"Meta OAuth code exchange failed: {_extract_meta_error(resp)}")

    token = str(resp.json().get("access_token") or "").strip()
    if not token:
        raise RuntimeError("Meta OAuth did not return an access_token.")
    return token


def _discover_ig_id_from_debug_token(access_token: str) -> Optional[str]:
    """
    For Meta Unified Login System-User Access Tokens (SUAT), the authorized
    Instagram Business Account IDs are listed directly inside `granular_scopes`.
    """
    app_id = settings.META_APP_ID.strip()
    app_secret = settings.META_APP_SECRET.strip()
    if not app_id or not app_secret:
        return None
    try:
        resp = requests.get(
            _graph_url("debug_token"),
            params={
                "input_token": access_token,
                "access_token": f"{app_id}|{app_secret}",
            },
            timeout=20,
        )
        if not resp.ok:
            return None
        data = resp.json().get("data") or {}
        granular = data.get("granular_scopes") or []
        preferred_scopes = (
            "instagram_content_publish",
            "instagram_basic",
            "instagram_manage_messages",
            "instagram_manage_comments",
        )
        for preferred in preferred_scopes:
            for entry in granular:
                if str(entry.get("scope") or "") == preferred:
                    targets = entry.get("target_ids") or []
                    if targets:
                        return str(targets[0])
    except Exception:
        logger.debug("debug_token IG discovery fallback skipped", exc_info=True)
    return None


def _discover_ig_from_assigned_accounts(access_token: str) -> Optional[Dict[str, str]]:
    """
    Primary official endpoint for Meta Unified Login System-User Access Tokens (SUAT):
    GET /{ver}/me/assigned_instagram_accounts
    """
    for fields in ("id,username,name,profile_picture_url", "id,username"):
        try:
            resp = requests.get(
                _graph_url("me/assigned_instagram_accounts"),
                params={
                    "fields": fields,
                    "access_token": access_token,
                },
                timeout=20,
            )
            if not resp.ok:
                logger.info(
                    "me/assigned_instagram_accounts (%s) returned %s: %s",
                    fields,
                    resp.status_code,
                    resp.text[:250],
                )
                continue
            items = resp.json().get("data") or []
            for acc in items:
                if isinstance(acc, dict) and acc.get("id"):
                    return {
                        "ig_user_id": str(acc["id"]),
                        "username": str(acc.get("username") or ""),
                        "name": str(acc.get("name") or acc.get("username") or ""),
                        "profile_picture_url": str(acc.get("profile_picture_url") or ""),
                    }
        except Exception:
            logger.debug("me/assigned_instagram_accounts lookup failed", exc_info=True)
    return None


def _discover_ig_from_businesses(access_token: str) -> Optional[Dict[str, str]]:
    """
    Secondary discovery for Business Portfolio SUAT tokens via /me/businesses.
    """
    try:
        resp = requests.get(
            _graph_url("me/businesses"),
            params={
                "fields": "id,name,owned_instagram_accounts{id,username,name,profile_picture_url},instagram_accounts{id,username,name,profile_picture_url}",
                "access_token": access_token,
            },
            timeout=20,
        )
        if not resp.ok:
            return None
        businesses = resp.json().get("data") or []
        for biz in businesses:
            for key in ("owned_instagram_accounts", "instagram_accounts"):
                accs = (biz.get(key) or {}).get("data") or []
                for acc in accs:
                    if isinstance(acc, dict) and acc.get("id"):
                        return {
                            "ig_user_id": str(acc["id"]),
                            "username": str(acc.get("username") or ""),
                            "name": str(acc.get("name") or biz.get("name") or ""),
                            "profile_picture_url": str(acc.get("profile_picture_url") or ""),
                        }
    except Exception:
        logger.debug("me/businesses IG discovery skipped", exc_info=True)
    return None


def verify_instagram_credentials(
    access_token: str,
    ig_user_id: str = "",
) -> Dict[str, str]:
    """
    Verifies a Meta Graph API Access Token (Unified Login SUAT or User Token)
    and resolves the connected Instagram Business/Creator Account ID, username,
    name, and avatar. Auto-discovers `ig_user_id` if blank.
    """
    token = access_token.strip()
    target_id = ig_user_id.strip()

    if not target_id:
        # 1) Official Meta Unified Login SUAT endpoint: /me/assigned_instagram_accounts
        assigned = _discover_ig_from_assigned_accounts(token)
        if assigned:
            return assigned

    if not target_id:
        # 2) Fallback: Meta Unified Login granular_scopes discovery via /debug_token
        discovered_id = _discover_ig_id_from_debug_token(token)
        if discovered_id:
            target_id = discovered_id

    if not target_id:
        # 3) Fallback: Business Portfolio owned Instagram accounts (/me/businesses)
        biz_ig = _discover_ig_from_businesses(token)
        if biz_ig:
            return biz_ig

    if not target_id:
        # 4) Fallback: Discover via linked Facebook Pages (/me/accounts)
        resp = requests.get(
            _graph_url("me/accounts"),
            params={
                "fields": "id,name,instagram_business_account{id,username,name,profile_picture_url}",
                "access_token": token,
            },
            timeout=25,
        )
        if resp.ok:
            pages = resp.json().get("data") or []
            for page in pages:
                ig_acc = page.get("instagram_business_account")
                if isinstance(ig_acc, dict) and ig_acc.get("id"):
                    return {
                        "ig_user_id": str(ig_acc["id"]),
                        "username": str(ig_acc.get("username") or ""),
                        "name": str(ig_acc.get("name") or page.get("name") or ""),
                        "profile_picture_url": str(ig_acc.get("profile_picture_url") or ""),
                    }
        else:
            raise RuntimeError(f"Meta token verification failed: {_extract_meta_error(resp)}")

        raise RuntimeError(
            "No Instagram Business/Creator account was found. "
            "Ensure your Instagram account is switched to Business/Creator and selected during Meta Login."
        )

    resp = requests.get(
        _graph_url(target_id),
        params={
            "fields": "id,username,name,profile_picture_url",
            "access_token": token,
        },
        timeout=25,
    )
    if not resp.ok:
        raise RuntimeError(f"Instagram account verification failed: {_extract_meta_error(resp)}")
    data = resp.json()
    return {
        "ig_user_id": str(data.get("id") or target_id),
        "username": str(data.get("username") or ""),
        "name": str(data.get("name") or ""),
        "profile_picture_url": str(data.get("profile_picture_url") or ""),
    }


def _poll_container_until_ready(
    creation_id: str,
    access_token: str,
    max_polls: int = 36,
    interval_sec: float = 3.0,
) -> None:
    """
    Polls Meta's IG Container status until `status_code == FINISHED`.
    """
    for attempt in range(max_polls):
        resp = requests.get(
            _graph_url(creation_id),
            params={
                "fields": "status_code,status",
                "access_token": access_token,
            },
            timeout=25,
        )
        if not resp.ok:
            raise RuntimeError(f"Failed checking Instagram upload status: {_extract_meta_error(resp)}")

        data = resp.json()
        code = str(data.get("status_code") or "").upper()
        logger.info("IG container %s poll %d -> status_code=%s", creation_id, attempt + 1, code)

        if code in ("FINISHED", "PUBLISHED"):
            return
        if code in ("ERROR", "EXPIRED"):
            detail = data.get("status") or code
            raise RuntimeError(f"Instagram media processing failed: {detail}")

        time.sleep(interval_sec)

    raise RuntimeError("Instagram media processing timed out before reaching FINISHED status.")


def _publish_container(
    ig_user_id: str,
    creation_id: str,
    access_token: str,
) -> Tuple[str, Optional[str]]:
    """
    Publishes a finished IG media container and fetches its live permalink.
    """
    pub_resp = requests.post(
        _graph_url(f"{ig_user_id}/media_publish"),
        data={
            "creation_id": creation_id,
            "access_token": access_token,
        },
        timeout=30,
    )
    if not pub_resp.ok:
        raise RuntimeError(f"Instagram media_publish failed: {_extract_meta_error(pub_resp)}")

    media_id = str(pub_resp.json().get("id") or "")
    if not media_id:
        raise RuntimeError("Instagram did not return a published media ID.")

    permalink: Optional[str] = None
    try:
        link_resp = requests.get(
            _graph_url(media_id),
            params={"fields": "permalink", "access_token": access_token},
            timeout=15,
        )
        if link_resp.ok:
            permalink = link_resp.json().get("permalink")
    except Exception:
        pass

    return media_id, permalink


def publish_reel_resumable(
    ig_user_id: str,
    access_token: str,
    video_path: Path,
    caption: str = "",
    share_to_feed: bool = True,
) -> Tuple[str, Optional[str]]:
    """
    Publishes a local MP4 file directly as an Instagram Reel via Meta's
    Resumable Upload API (`rupload.facebook.com`). Works even from localhost!
    """
    ver = settings.INSTAGRAM_GRAPH_VERSION.strip() or "v22.0"
    video_bytes = video_path.read_bytes()
    file_size = len(video_bytes)
    if file_size == 0:
        raise RuntimeError("Uploaded video file is empty.")

    # Step 1: Initialize Resumable Container
    init_resp = requests.post(
        _graph_url(f"{ig_user_id}/media"),
        data={
            "media_type": "REELS",
            "upload_type": "resumable",
            "caption": caption.strip(),
            "share_to_feed": "true" if share_to_feed else "false",
            "access_token": access_token,
        },
        timeout=30,
    )
    if not init_resp.ok:
        raise RuntimeError(f"Instagram Reel container init failed: {_extract_meta_error(init_resp)}")

    init_data = init_resp.json()
    creation_id = str(init_data.get("id") or "")
    upload_uri = str(init_data.get("uri") or f"{RUPLOAD_BASE}/{ver}/{creation_id}")
    if not creation_id:
        raise RuntimeError("Meta API did not return a Reel container ID.")

    # Step 2: Upload raw MP4 binary directly to rupload.facebook.com
    upload_resp = requests.post(
        upload_uri,
        headers={
            "Authorization": f"OAuth {access_token}",
            "offset": "0",
            "file_size": str(file_size),
            "Content-Type": "application/octet-stream",
        },
        data=video_bytes,
        timeout=180,
    )
    if not upload_resp.ok:
        raise RuntimeError(f"Instagram binary Reel upload failed: {_extract_meta_error(upload_resp)}")

    # Step 3: Poll until Meta finishes transcoding
    _poll_container_until_ready(creation_id, access_token, max_polls=40, interval_sec=3.0)

    # Step 4: Publish
    return _publish_container(ig_user_id, creation_id, access_token)


def _fit_image_with_blur_canvas(rgb: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """
    Fits any image cleanly into `(target_w, target_h)` without cropping logos or text,
    filling any side/vertical margin with a refined softly-blurred color-matched backdrop.
    """
    bg = ImageOps.fit(rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=28))
    fg = rgb.copy()
    fg.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    x = (target_w - fg.width) // 2
    y = (target_h - fg.height) // 2
    bg.paste(fg, (x, y))
    return bg


def convert_to_instagram_jpeg(
    source_path: Path,
    dest_jpg_path: Path,
    *,
    enforce_feed_ratio: bool = False,
    target_size: Optional[Tuple[int, int]] = None,
) -> Path:
    """
    Instagram Graph API requires JPEG format for `image_url` posts/stories/carousels.
    - When `target_size` is provided (e.g. `(1080, 1350)` for Carousels), fits every
      slide cleanly to identical dimensions so mixed-ratio images never fail Meta's
      carousel validation.
    - When `enforce_feed_ratio=True`, ensures ratio stays strictly inside Meta Feed's
      supported `[0.8 (4:5) .. 1.91 (1.91:1)]` range (e.g. adapting 9:16 posters to 4:5).
    """
    with Image.open(source_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        rgb = img.convert("RGB")
        w, h = rgb.size

        if target_size is not None:
            rgb = _fit_image_with_blur_canvas(rgb, target_size[0], target_size[1])
        elif enforce_feed_ratio and h > 0:
            ratio = w / float(h)
            if ratio < 0.80:
                # Tall image (e.g. 9:16 poster) -> adapt cleanly to 4:5 (1080x1350)
                rgb = _fit_image_with_blur_canvas(rgb, 1080, 1350)
            elif ratio > 1.91:
                # Ultra-wide banner -> adapt cleanly to 1.91:1 (1080x566)
                rgb = _fit_image_with_blur_canvas(rgb, 1080, 566)

        rgb.save(dest_jpg_path, format="JPEG", quality=93, optimize=True)
    return dest_jpg_path


def _upload_ephemeral_imgbb(jpg_path: Path) -> str:
    """
    Uploads a temporary auto-expiring (10 min) JPEG to ImgBB when `IMGBB_API_KEY`
    is configured, allowing Image/Banner publishing to Instagram even from localhost.
    """
    b64 = base64.b64encode(jpg_path.read_bytes()).decode("ascii")
    resp = requests.post(
        "https://api.imgbb.com/1/upload",
        data={
            "key": settings.IMGBB_API_KEY.strip(),
            "image": b64,
            "expiration": "600",
        },
        timeout=30,
    )
    if not resp.ok:
        raise RuntimeError(f"Temporary ImgBB upload failed: {resp.text[:240]}")
    data = resp.json()
    url = data.get("data", {}).get("url")
    if not url:
        raise RuntimeError("ImgBB did not return a public image URL.")
    return str(url)


def publish_image_post(
    ig_user_id: str,
    access_token: str,
    jpg_path: Path,
    caption: str = "",
    placement: str = "FEED",
    public_temp_url: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """
    Publishes a JPEG Banner/Poster to Instagram Feed (`FEED`) or Story (`STORIES`).
    Requires a publicly reachable HTTPS `image_url` via either `PUBLIC_BASE_URL`
    (ngrok/domain) or `IMGBB_API_KEY`.
    """
    image_url = public_temp_url
    if not image_url and settings.IMGBB_API_KEY.strip():
        image_url = _upload_ephemeral_imgbb(jpg_path)

    if not image_url:
        raise RuntimeError(
            "Instagram Graph API requires a public HTTPS URL to fetch Banner/Poster images. "
            "Set PUBLIC_BASE_URL (e.g. your ngrok/Cloudflare HTTPS URL) or a free IMGBB_API_KEY in backend/.env. "
            "(Note: Video Reels upload directly without needing a public URL!)"
        )

    payload: Dict[str, Any] = {
        "image_url": image_url,
        "access_token": access_token,
    }
    if placement.upper() == "STORIES":
        payload["media_type"] = "STORIES"
    else:
        payload["caption"] = caption.strip()

    init_resp = requests.post(
        _graph_url(f"{ig_user_id}/media"),
        data=payload,
        timeout=30,
    )
    if not init_resp.ok:
        raise RuntimeError(f"Instagram image container creation failed: {_extract_meta_error(init_resp)}")

    creation_id = str(init_resp.json().get("id") or "")
    if not creation_id:
        raise RuntimeError("Instagram did not return an image container ID.")

    _poll_container_until_ready(creation_id, access_token, max_polls=20, interval_sec=2.0)
    return _publish_container(ig_user_id, creation_id, access_token)


def publish_carousel_post(
    ig_user_id: str,
    access_token: str,
    jpg_paths: List[Path],
    caption: str = "",
    public_temp_urls: Optional[List[Optional[str]]] = None,
) -> Tuple[str, Optional[str]]:
    """
    Publishes a multi-slide Instagram Carousel (2 to 10 swipeable images: 2/2, 3/3, 4/4 ... 10/10)
    via official Meta Graph API v22.0:
      1. Creates each child container with `is_carousel_item=true`
      2. Polls every child container until `FINISHED`
      3. Creates parent container with `media_type=CAROUSEL` & `children=<ids>`
      4. Polls parent container & publishes via `/{ig_user_id}/media_publish`
    """
    total = len(jpg_paths)
    if total < 2 or total > 10:
        raise RuntimeError("Instagram Carousel posts require between 2 and 10 images.")

    urls = public_temp_urls or [None] * total
    child_ids: List[str] = []

    for idx, jpg_path in enumerate(jpg_paths):
        slide_url = urls[idx] if idx < len(urls) else None
        if not slide_url and settings.IMGBB_API_KEY.strip():
            slide_url = _upload_ephemeral_imgbb(jpg_path)
        if not slide_url:
            raise RuntimeError(
                "Instagram Graph API requires a public HTTPS URL to fetch Carousel images. "
                "Ensure PUBLIC_BASE_URL or META_REDIRECT_URI uses HTTPS (or configure IMGBB_API_KEY)."
            )

        child_resp = requests.post(
            _graph_url(f"{ig_user_id}/media"),
            data={
                "image_url": slide_url,
                "is_carousel_item": "true",
                "access_token": access_token,
            },
            timeout=30,
        )
        if not child_resp.ok:
            raise RuntimeError(
                f"Instagram carousel slide {idx + 1}/{total} failed: {_extract_meta_error(child_resp)}"
            )
        cid = str(child_resp.json().get("id") or "")
        if not cid:
            raise RuntimeError(f"Instagram did not return a container ID for slide {idx + 1}/{total}.")
        child_ids.append(cid)

    # Wait for all child items to reach FINISHED status
    for cid in child_ids:
        _poll_container_until_ready(cid, access_token, max_polls=20, interval_sec=2.0)

    # Create parent CAROUSEL container
    parent_resp = requests.post(
        _graph_url(f"{ig_user_id}/media"),
        data={
            "media_type": "CAROUSEL",
            "children": ",".join(child_ids),
            "caption": caption.strip(),
            "access_token": access_token,
        },
        timeout=30,
    )
    if not parent_resp.ok:
        raise RuntimeError(
            f"Instagram carousel container creation failed: {_extract_meta_error(parent_resp)}"
        )

    parent_id = str(parent_resp.json().get("id") or "")
    if not parent_id:
        raise RuntimeError("Instagram did not return a parent carousel container ID.")

    _poll_container_until_ready(parent_id, access_token, max_polls=25, interval_sec=2.0)
    return _publish_container(ig_user_id, parent_id, access_token)
