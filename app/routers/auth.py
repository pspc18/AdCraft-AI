import hmac
import json
import logging
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import BusinessProfile, NotificationLog, OtpVerification, User
from app.schemas import (
    AuthResponse,
    SendOtpRequest,
    SendOtpResponse,
    UserOut,
    VerifyOtpRequest,
)
from app.services.auth_service import create_access_token, verify_mock_otp
from app.services.whatsapp_service import is_whatsapp_configured, send_whatsapp_otp

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["Authentication"])
settings = get_settings()

MAX_OTP_ATTEMPTS = 5


def _ensure_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _generate_six_digit_otp() -> str:
    return f"{secrets.randbelow(900000) + 100000}"


@router.post("/send-otp", response_model=SendOtpResponse)
def send_otp(
    payload: SendOtpRequest,
    db: Session = Depends(get_db),
) -> SendOtpResponse:
    """
    Checks account existence, generates a real 6-digit OTP, stores it in SQLite
    with 5-minute expiry, and delivers it live to the user's WhatsApp via Chatway.
    """
    existing_user = db.query(User).filter(User.phone == payload.phone).first()
    if existing_user is not None and not getattr(existing_user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated by admin. Please contact support to reactivate.",
        )
    biz_name = None
    if existing_user is not None:
        profile = (
            db.query(BusinessProfile)
            .filter(BusinessProfile.user_id == existing_user.id)
            .first()
        )
        biz_name = profile.business_name if profile else None

    now = datetime.now(timezone.utc)
    cooldown = max(10, int(settings.OTP_RESEND_COOLDOWN_SECONDS))
    expire_minutes = max(2, int(settings.OTP_EXPIRE_MINUTES))

    # Anti-spam resend cooldown check
    latest_otp = (
        db.query(OtpVerification)
        .filter(OtpVerification.phone == payload.phone, OtpVerification.is_used.is_(False))
        .order_by(OtpVerification.created_at.desc())
        .first()
    )
    if latest_otp is not None:
        elapsed = (now - _ensure_aware_utc(latest_otp.created_at)).total_seconds()
        if elapsed < cooldown:
            wait_sec = max(1, int(cooldown - elapsed))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"OTP already sent on WhatsApp. Please wait {wait_sec}s before requesting a new code.",
            )

    # Invalidate older active OTPs for this phone
    db.query(OtpVerification).filter(
        OtpVerification.phone == payload.phone,
        OtpVerification.is_used.is_(False),
    ).update({"is_used": True})

    use_whatsapp = is_whatsapp_configured()
    otp_code = _generate_six_digit_otp() if use_whatsapp else "123456"
    delivery_channel = "whatsapp" if use_whatsapp else "mock"

    if use_whatsapp:
        wa_result = send_whatsapp_otp(
            phone=payload.phone,
            otp_code=otp_code,
            is_new_user=(existing_user is None),
            business_name=biz_name,
            expire_minutes=expire_minutes,
        )
        wa_ok = wa_result.get("status") == "success"
        db.add(
            NotificationLog(
                user_id=existing_user.id if existing_user else None,
                channel="whatsapp",
                category="otp_login",
                title="WhatsApp Login OTP",
                body=f"6-digit OTP dispatched to +91 {payload.phone[:2]}******{payload.phone[-2:]}",
                data_json=json.dumps({"phone_last4": payload.phone[-4:], "is_new_user": existing_user is None}),
                status="sent" if wa_ok else "failed",
                is_read=True,
                error_message=None if wa_ok else str(wa_result.get("message") or "WhatsApp dispatch failed"),
            )
        )
        if not wa_ok:
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Could not send WhatsApp OTP: {wa_result.get('message', 'Gateway error')}. Please check your WhatsApp number and try again.",
            )

    otp_row = OtpVerification(
        phone=payload.phone,
        otp_code=otp_code,
        delivery_channel=delivery_channel,
        attempts=0,
        is_used=False,
        expires_at=now + timedelta(minutes=expire_minutes),
    )
    db.add(otp_row)
    db.commit()

    masked_phone = f"+91 {payload.phone[:5]} {payload.phone[5:]}"
    if existing_user is not None:
        greeting = f"Welcome back{f', {biz_name}' if biz_name else ''}!"
        msg = (
            f"{greeting} 6-digit OTP sent on WhatsApp to {masked_phone}."
            if use_whatsapp
            else f"{greeting} Enter OTP to sign in."
        )
    else:
        msg = (
            f"6-digit OTP sent on WhatsApp to {masked_phone} to create your studio account."
            if use_whatsapp
            else "New mobile number detected. Verify OTP to create your studio account."
        )

    return SendOtpResponse(
        message=msg,
        phone=payload.phone,
        account_exists=existing_user is not None,
        is_onboarded=bool(existing_user.is_onboarded) if existing_user else False,
        business_name=biz_name,
        delivery_channel=delivery_channel,
        otp_expires_in_seconds=expire_minutes * 60,
        resend_cooldown_seconds=cooldown,
    )


@router.post("/verify-otp", response_model=AuthResponse)
def verify_otp(payload: VerifyOtpRequest, db: Session = Depends(get_db)) -> AuthResponse:
    """
    Verifies the 6-digit WhatsApp OTP stored in SQLite (with expiry & attempt limits).
    - If mobile number exists: signs into the existing account.
    - If mobile number is new: creates a new user account with `is_onboarded=False`.
    """
    submitted = payload.otp.strip()
    now = datetime.now(timezone.utc)

    latest_otp = (
        db.query(OtpVerification)
        .filter(
            OtpVerification.phone == payload.phone,
            OtpVerification.is_used.is_(False),
        )
        .order_by(OtpVerification.created_at.desc())
        .first()
    )

    if is_whatsapp_configured():
        if latest_otp is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No active OTP found. Please request a fresh WhatsApp OTP.",
            )

        if _ensure_aware_utc(latest_otp.expires_at) < now:
            latest_otp.is_used = True
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This WhatsApp OTP has expired. Tap Resend OTP to get a new code.",
            )

        if latest_otp.attempts >= MAX_OTP_ATTEMPTS:
            latest_otp.is_used = True
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Too many wrong attempts. Tap Resend OTP for a fresh WhatsApp code.",
            )

        if not hmac.compare_digest(latest_otp.otp_code, submitted):
            latest_otp.attempts += 1
            remaining = max(0, MAX_OTP_ATTEMPTS - latest_otp.attempts)
            if remaining == 0:
                latest_otp.is_used = True
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Incorrect WhatsApp OTP. {remaining} attempt{'s' if remaining != 1 else ''} remaining."
                    if remaining > 0
                    else "Too many wrong attempts. Please tap Resend OTP for a new WhatsApp code."
                ),
            )

        latest_otp.is_used = True
    else:
        # Dev/offline mock fallback only when WHATSAPP_OTP_ENABLED=false
        if not verify_mock_otp(submitted):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid OTP. Please enter the verification code.",
            )
        if latest_otp is not None:
            latest_otp.is_used = True

    user = db.query(User).filter(User.phone == payload.phone).first()
    if user is not None and not getattr(user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated by admin. Please contact support to reactivate.",
        )
    is_new_user = False
    if user is None:
        is_new_user = True
        user = User(phone=payload.phone, is_onboarded=False)
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        db.commit()

    masked_last4 = payload.phone[-4:] if len(payload.phone) >= 4 else payload.phone
    db.add(
        NotificationLog(
            user_id=user.id,
            channel="whatsapp" if is_whatsapp_configured() else "in_app",
            category="account_login",
            title="🎉 Welcome to AdCraft AI Studio!" if is_new_user else "🔐 Signed In Successfully",
            body=(
                f"Your new studio account (+91 ••••••{masked_last4}) is ready with a 7-Day Free Trial (1 AI Video + 2 Posters)."
                if is_new_user
                else f"Verified login on +91 ••••••{masked_last4} via WhatsApp OTP."
            ),
            data_json=json.dumps({"screen": "Home", "is_new_user": is_new_user}),
            status="sent",
            is_read=False,
        )
    )
    db.commit()

    token = create_access_token(user_id=user.id, phone=user.phone)
    return AuthResponse(
        access_token=token,
        is_new_user=is_new_user,
        user=UserOut.model_validate(user),
    )


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)
