from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models import BusinessProfile, User
from app.schemas import (
    AuthResponse,
    SendOtpRequest,
    SendOtpResponse,
    UserOut,
    VerifyOtpRequest,
)
from app.services.auth_service import create_access_token, verify_mock_otp

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/send-otp", response_model=SendOtpResponse)
def send_otp(
    payload: SendOtpRequest,
    db: Session = Depends(get_db),
) -> SendOtpResponse:
    """
    Checks whether this mobile number already has an account in SQLite
    and returns account status so the app presents a clean Sign-In vs
    Create Account flow.
    """
    existing_user = db.query(User).filter(User.phone == payload.phone).first()
    if existing_user is not None:
        profile = (
            db.query(BusinessProfile)
            .filter(BusinessProfile.user_id == existing_user.id)
            .first()
        )
        biz_name = profile.business_name if profile else None
        return SendOtpResponse(
            message=(
                f"Welcome back{f', {biz_name}' if biz_name else ''}! Enter OTP to sign in."
            ),
            phone=payload.phone,
            account_exists=True,
            is_onboarded=bool(existing_user.is_onboarded),
            business_name=biz_name,
        )

    return SendOtpResponse(
        message="New mobile number detected. Verify OTP to create your studio account.",
        phone=payload.phone,
        account_exists=False,
        is_onboarded=False,
        business_name=None,
    )


@router.post("/verify-otp", response_model=AuthResponse)
def verify_otp(payload: VerifyOtpRequest, db: Session = Depends(get_db)) -> AuthResponse:
    """
    Verifies OTP (123456 or 1234 for MVP).
    - If mobile number exists: signs into the existing account.
    - If mobile number is new: creates a new user account with `is_onboarded=False`.
    """
    if not verify_mock_otp(payload.otp):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid OTP. Please enter 123456 for MVP verification.",
        )

    user = db.query(User).filter(User.phone == payload.phone).first()
    is_new_user = False
    if user is None:
        is_new_user = True
        user = User(phone=payload.phone, is_onboarded=False)
        db.add(user)
        db.commit()
        db.refresh(user)

    token = create_access_token(user_id=user.id, phone=user.phone)
    return AuthResponse(
        access_token=token,
        is_new_user=is_new_user,
        user=UserOut.model_validate(user),
    )


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)
