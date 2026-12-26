import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

RUNTIME_WA_CONFIG_PATH = settings.STORAGE_DIR / "whatsapp_config.json"


def _load_runtime_wa_config() -> Dict[str, str]:
    if RUNTIME_WA_CONFIG_PATH.exists():
        try:
            data = json.loads(RUNTIME_WA_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "api_url": str(data.get("api_url") or "").strip(),
                    "username": str(data.get("username") or "").strip(),
                    "token": str(data.get("token") or "").strip(),
                }
        except Exception as exc:
            logger.warning("[WhatsApp] Failed reading runtime config: %s", exc)
    return {}


def resolve_chatway_credentials() -> Tuple[str, str, str]:
    rt = _load_runtime_wa_config()
    api_url = rt.get("api_url") or settings.CHATWAY_API_URL.strip() or "https://int.chatway.in/api/send-msg"
    username = rt.get("username") or settings.CHATWAY_USERNAME.strip()
    token = rt.get("token") or settings.CHATWAY_TOKEN.strip()
    return api_url, username, token


def save_whatsapp_runtime_config(api_url: str, username: str, token: str) -> Dict[str, Any]:
    cleaned_url = (api_url or "").strip() or "https://int.chatway.in/api/send-msg"
    cleaned_user = (username or "").strip()
    cleaned_tok = (token or "").strip()
    if not cleaned_user or not cleaned_tok:
        raise ValueError("Both Chatway Username and Token are required.")
    RUNTIME_WA_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_WA_CONFIG_PATH.write_text(
        json.dumps(
            {
                "api_url": cleaned_url,
                "username": cleaned_user,
                "token": cleaned_tok,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return get_whatsapp_config_status()


def get_whatsapp_config_status() -> Dict[str, Any]:
    api_url, username, token = resolve_chatway_credentials()
    configured = bool(settings.WHATSAPP_OTP_ENABLED and api_url and username and token)
    return {
        "configured": configured,
        "api_url": api_url,
        "username": username if username else "",
        "token_set": bool(token),
    }


def format_indian_mobile(mobile: str) -> str:
    """
    Clean and format Indian mobile number with 91 prefix (matches blumtech-library WhatsAppService).
    """
    digits = re.sub(r"\D", "", mobile or "")
    if len(digits) == 10:
        return f"91{digits}"
    if len(digits) == 11 and digits.startswith("0"):
        return f"91{digits[1:]}"
    if len(digits) == 12 and digits.startswith("91"):
        return digits
    if digits and not digits.startswith("91"):
        return f"91{digits}"
    return digits


def is_whatsapp_configured() -> bool:
    api_url, username, token = resolve_chatway_credentials()
    return bool(settings.WHATSAPP_OTP_ENABLED and api_url and username and token)


def send_whatsapp_message(
    to_mobile: str,
    text: str,
    file_url: Optional[str] = None,
    filename: Optional[str] = None,
    timeout: int = 12,
) -> Dict[str, Any]:
    """
    Send a WhatsApp message via Chatway HTTP API gateway (same gateway as blumtech-library).
    Returns: {"status": "success" | "error", "message": str, "response": Any}
    """
    normalized = format_indian_mobile(to_mobile)
    if not normalized or len(normalized) < 12:
        logger.warning("[WhatsApp] Invalid mobile number: %s", to_mobile)
        return {"status": "error", "message": "Invalid mobile number."}

    api_url, username, token = resolve_chatway_credentials()

    if not api_url or not username or not token:
        logger.warning("[WhatsApp] Chatway credentials not configured.")
        return {"status": "error", "message": "WhatsApp gateway credentials are not configured."}

    params: Dict[str, str] = {
        "username": username,
        "token": token,
        "number": normalized,
    }
    if text:
        params["message"] = text
    if file_url:
        params["fileurl"] = file_url
    if filename:
        params["filename"] = filename

    try:
        logger.info("[WhatsApp] Sending message to %s***%s", normalized[:4], normalized[-3:])
        resp = requests.get(api_url, params=params, timeout=timeout)
        raw_text = resp.text or ""

        if resp.status_code >= 400:
            logger.error("[WhatsApp] HTTP %s from Chatway: %s", resp.status_code, raw_text[:300])
            return {
                "status": "error",
                "message": f"WhatsApp gateway HTTP {resp.status_code}",
                "response": raw_text,
            }

        is_success = True
        gateway_error: Optional[str] = None
        parsed: Any = raw_text

        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                if str(parsed.get("status", "")).lower() == "error":
                    is_success = False
                    gateway_error = str(parsed.get("message") or "Gateway returned error")
            elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                if str(parsed[0].get("status", "")).lower() == "error":
                    is_success = False
                    gateway_error = str(parsed[0].get("message") or "Gateway returned error")
        except ValueError:
            # Some gateways return plain text OK strings
            if "error" in raw_text.lower() and "success" not in raw_text.lower():
                is_success = False
                gateway_error = raw_text[:200]

        if not is_success:
            logger.warning("[WhatsApp] Gateway rejected message to %s: %s", normalized[-4:], gateway_error)
            return {
                "status": "error",
                "message": gateway_error or "WhatsApp gateway rejected message",
                "response": parsed,
            }

        logger.info("[WhatsApp] Message delivered to ***%s", normalized[-4:])
        return {"status": "success", "message": "WhatsApp message sent", "response": parsed}
    except requests.RequestException as exc:
        logger.error("[WhatsApp] Network error sending message: %s", exc)
        return {"status": "error", "message": f"WhatsApp network error: {exc}"}
    except Exception as exc:
        logger.exception("[WhatsApp] Unexpected error sending message")
        return {"status": "error", "message": str(exc)}


def send_whatsapp_otp(
    phone: str,
    otp_code: str,
    *,
    is_new_user: bool = False,
    business_name: Optional[str] = None,
    expire_minutes: int = 5,
) -> Dict[str, Any]:
    """
    Send a clean, high-trust 6-digit login/signup OTP via WhatsApp.
    """
    action_label = (
        "Create New Studio Account"
        if is_new_user
        else (f"Sign In — {business_name}" if business_name else "Account Sign-In")
    )
    lines = [
        "🔐 *AdCraft AI Studio — Verification Code*",
        "",
        f"Your 6-digit OTP is: *{otp_code}*",
        "",
        f"• *Action:* {action_label}",
        f"• *Valid For:* {expire_minutes} minutes",
        "• Do *not* share this code with anyone.",
        "",
        "_Powered by AdCraft AI Studio_",
    ]
    return send_whatsapp_message(phone, "\n".join(lines))
