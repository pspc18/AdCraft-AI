from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models import User
from app.schemas import SelectPlanRequest, SubscriptionStatusResponse
from app.services.subscription_service import (
    activate_paid_plan,
    build_subscription_status,
)

router = APIRouter(prefix="/subscription", tags=["Subscription & Plans"])


@router.get("/status", response_model=SubscriptionStatusResponse)
def get_subscription_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubscriptionStatusResponse:
    """
    Returns the signed-in user's active plan (7-Day Free Trial, Lite ₹899,
    Growth ₹2,100, or Scale ₹6,700), Day-8 expiry flag, exact Video/Poster
    quotas, feature entitlements, and invoice history.
    """
    return build_subscription_status(db, current_user)


@router.post("/select", response_model=SubscriptionStatusResponse)
def select_subscription_plan(
    payload: SelectPlanRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubscriptionStatusResponse:
    """
    Activates Lite (₹899), Growth (₹2,100), or Scale (₹6,700) for 28 days,
    resetting AI Image & AI Video quotas and unlocking tier features immediately.
    """
    return activate_paid_plan(db, current_user, payload.plan_id)
