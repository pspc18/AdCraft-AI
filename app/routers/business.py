import json
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import BusinessProfile, NotificationLog, User
from app.schemas import (
    AiBusinessBriefRequest,
    AiBusinessBriefResponse,
    AiCategorySuggestionsRequest,
    AiCategorySuggestionsResponse,
    AiGrammarCheckRequest,
    AiGrammarCheckResponse,
    AiOverviewSuggestionsRequest,
    AiOverviewSuggestionsResponse,
    AiVoiceTranscribeResponse,
    BusinessProfileIn,
    BusinessProfileOut,
    DailyPosterIdeasRequest,
    DailyPosterIdeasResponse,
    GoogleBusinessLookupRequest,
    GoogleBusinessLookupResponse,
    LogoUploadResponse,
    OfferSuggestionsRequest,
    OfferSuggestionsResponse,
)
from app.services.fcm_service import notify_user_async
from app.services.gemini_service import (
    check_and_fix_grammar,
    generate_ai_business_brief,
    generate_ai_category_suggestions,
    generate_business_overview_suggestions,
    generate_daily_poster_ideas,
    generate_offer_suggestions,
    lookup_business_on_google,
    transcribe_business_voice_audio,
)
from app.services.image_service import compress_and_save_logo

router = APIRouter(prefix="/business", tags=["Business Profile"])
settings = get_settings()

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_LOGO_BYTES = 10 * 1024 * 1024  # 10 MB upload cap before compression


def _profile_to_out(profile: BusinessProfile) -> BusinessProfileOut:
    logo_url = f"/api/business/logo/{profile.user_id}" if profile.logo_path else None
    return BusinessProfileOut(
        id=profile.id,
        user_id=profile.user_id,
        business_name=profile.business_name,
        industry_category=profile.industry_category,
        tagline=profile.tagline,
        business_description=getattr(profile, "business_description", "") or "",
        products_services=getattr(profile, "products_services", "") or "",
        usp_highlights=getattr(profile, "usp_highlights", "") or "",
        customer_pain_points=getattr(profile, "customer_pain_points", "") or "",
        price_or_offer_range=getattr(profile, "price_or_offer_range", "") or "",
        service_area=getattr(profile, "service_area", "") or "",
        preferred_cta=getattr(profile, "preferred_cta", "") or "",
        trust_proof=getattr(profile, "trust_proof", "") or "",
        primary_color=profile.primary_color,
        secondary_color=profile.secondary_color,
        target_audience=profile.target_audience,
        default_language=profile.default_language,
        brand_tone=profile.brand_tone,
        store_address=profile.store_address,
        whatsapp_number=profile.whatsapp_number,
        instagram_or_website=profile.instagram_or_website,
        logo_url=logo_url,
        created_at=profile.created_at,
        updated_at=profile.updated_at,
    )


@router.get("/profile", response_model=BusinessProfileOut)
def get_business_profile(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BusinessProfileOut:
    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == current_user.id)
        .first()
    )
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Business profile not found. Please complete onboarding.",
        )
    return _profile_to_out(profile)


@router.post("/profile", response_model=BusinessProfileOut)
def upsert_business_profile(
    payload: BusinessProfileIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BusinessProfileOut:
    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == current_user.id)
        .first()
    )

    was_onboarded = bool(current_user.is_onboarded)
    if profile is None:
        profile = BusinessProfile(user_id=current_user.id, **payload.model_dump())
        db.add(profile)
    else:
        for field, value in payload.model_dump().items():
            setattr(profile, field, value)

    current_user.is_onboarded = True
    db.commit()
    db.refresh(profile)

    if not was_onboarded:
        notify_user_async(
            current_user.id,
            category="brand_ready",
            title=f"✨ {profile.business_name} Studio is Ready!",
            body="Your brand palette, logo & 3 daily AI Poster Ideas are unlocked. Create your first viral ad!",
            data={"screen": "PosterGenerator"},
            channel_id="adcraft_default",
        )
    else:
        db.add(
            NotificationLog(
                user_id=current_user.id,
                channel="in_app",
                category="brand_updated",
                title="🎨 Brand Profile Updated",
                body=f"{profile.business_name} ({profile.industry_category}) colors, language ({profile.default_language}) & identity saved.",
                data_json=json.dumps({"screen": "Profile"}),
                status="sent",
                is_read=False,
            )
        )
        db.commit()

    return _profile_to_out(profile)


@router.post("/logo", response_model=LogoUploadResponse)
async def upload_brand_logo(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> LogoUploadResponse:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image format. Upload PNG, JPG, or WEBP.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded logo file is empty.",
        )
    if len(raw_bytes) > MAX_LOGO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Logo file exceeds 10 MB limit.",
        )

    destination = settings.LOGOS_DIR / f"user_{current_user.id}.png"
    try:
        compress_and_save_logo(raw_bytes, destination)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file: {exc}",
        ) from exc

    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == current_user.id)
        .first()
    )
    if profile is None:
        profile = BusinessProfile(
            user_id=current_user.id,
            business_name="My Brand",
            industry_category="Other",
            logo_path=str(destination),
        )
        db.add(profile)
    else:
        profile.logo_path = str(destination)

    db.commit()

    return LogoUploadResponse(
        message="Logo compressed and saved successfully.",
        logo_url=f"/api/business/logo/{current_user.id}",
    )


@router.get("/logo/{user_id}")
def get_brand_logo(user_id: int, db: Session = Depends(get_db)) -> FileResponse:
    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == user_id)
        .first()
    )
    if profile is None or not profile.logo_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Brand logo not found.",
        )

    logo_file = Path(profile.logo_path)
    if not logo_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Logo file missing on disk.",
        )

    return FileResponse(logo_file, media_type="image/png")


@router.post("/ai-offer-suggestions", response_model=OfferSuggestionsResponse)
def ai_offer_suggestions(
    payload: OfferSuggestionsRequest,
    current_user: User = Depends(get_current_user),
) -> OfferSuggestionsResponse:
    try:
        return generate_offer_suggestions(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not generate AI suggestions: {exc}",
        ) from exc


@router.post("/ai-brief-assist", response_model=AiBusinessBriefResponse)
def ai_business_brief_assist(
    payload: AiBusinessBriefRequest,
    current_user: User = Depends(get_current_user),
) -> AiBusinessBriefResponse:
    """
    Universal AI Business Strategist for INFINITE business types:
    Takes a business name, ANY custom niche, and optional rough products/services,
    and returns a structured agency-grade marketing brief (tagline, description,
    product list, USPs, customer pain points, target buyers, offer angle & CTA).
    """
    try:
        return generate_ai_business_brief(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not generate AI business brief: {exc}",
        ) from exc


@router.post("/ai-overview-suggestions", response_model=AiOverviewSuggestionsResponse)
def ai_business_overview_suggestions(
    payload: AiOverviewSuggestionsRequest,
    current_user: User = Depends(get_current_user),
) -> AiOverviewSuggestionsResponse:
    """
    Suggests 3 professional 'What Does Your Business Do?' overviews immediately
    based on the user's Brand Name.
    """
    try:
        return generate_business_overview_suggestions(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not generate overview suggestions: {exc}",
        ) from exc


@router.post("/google-lookup", response_model=GoogleBusinessLookupResponse)
def google_business_lookup(
    payload: GoogleBusinessLookupRequest,
    current_user: User = Depends(get_current_user),
) -> GoogleBusinessLookupResponse:
    """
    Worldwide live Google Search lookup using the user's registered mobile number
    (with smart Brand Name fallback) to auto-discover Business Name, Brief Overview,
    Industry/Niche, Products/Services, City/Address & Website.
    """
    try:
        return lookup_business_on_google(
            payload,
            fallback_phone=getattr(current_user, "phone", None),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not search Google for business details: {exc}",
        ) from exc


@router.post("/ai-category-suggestions", response_model=AiCategorySuggestionsResponse)
def ai_category_suggestions(
    payload: AiCategorySuggestionsRequest,
    current_user: User = Depends(get_current_user),
) -> AiCategorySuggestionsResponse:
    """
    Returns 8-10 compact, AI-tailored Business Type / Niche suggestions derived
    directly from the user's Brand Name and Brief Business Overview.
    """
    try:
        return generate_ai_category_suggestions(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not generate AI category suggestions: {exc}",
        ) from exc


@router.post("/ai-check-grammar", response_model=AiGrammarCheckResponse)
def ai_check_grammar(
    payload: AiGrammarCheckRequest,
    current_user: User = Depends(get_current_user),
) -> AiGrammarCheckResponse:
    """
    Fixes spelling, grammar, punctuation & phrasing for any business input field
    while keeping brand names, products, prices & language intact.
    """
    try:
        return check_and_fix_grammar(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Grammar check failed: {exc}",
        ) from exc


@router.post("/ai-voice-transcribe", response_model=AiVoiceTranscribeResponse)
async def ai_voice_transcribe(
    file: UploadFile = File(...),
    field_label: str = Form("Business Detail"),
    business_name: str = Form(""),
    language: str = Form("English"),
    current_user: User = Depends(get_current_user),
) -> AiVoiceTranscribeResponse:
    """
    Transcribes a short spoken voice recording (Hindi / Hinglish / English) into
    clean, grammar-checked text ready to fill any onboarding form field.
    """
    raw_bytes = await file.read()
    if not raw_bytes or len(raw_bytes) > 12 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or empty voice recording (max 12 MB).",
        )
    try:
        return transcribe_business_voice_audio(
            raw_bytes,
            file.content_type or "audio/mp4",
            field_label=field_label,
            business_name=business_name,
            language=language,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Voice transcription failed: {exc}",
        ) from exc


@router.post("/ai-daily-poster-ideas", response_model=DailyPosterIdeasResponse)
def ai_daily_poster_ideas(
    payload: DailyPosterIdeasRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DailyPosterIdeasResponse:
    profile = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.user_id == current_user.id)
        .first()
    )
    enriched = DailyPosterIdeasRequest(
        date_key=payload.date_key,
        business_name=payload.business_name or (profile.business_name if profile else "My Brand"),
        industry_category=payload.industry_category or (profile.industry_category if profile else "General Business"),
        tagline=payload.tagline or (profile.tagline if profile else ""),
        target_audience=payload.target_audience or (profile.target_audience if profile else "General Customers"),
        language=payload.language or (profile.default_language if profile else "English"),
        store_address=payload.store_address or (profile.store_address if profile else ""),
    )
    try:
        res = generate_daily_poster_ideas(current_user.id, enriched, db=db, profile=profile)
        # Log once per date_key in Workflow Notification Logs
        date_marker = f'"date_key": "{enriched.date_key}"'
        already_logged = (
            db.query(NotificationLog)
            .filter(
                NotificationLog.user_id == current_user.id,
                NotificationLog.category == "daily_ideas",
                NotificationLog.data_json.contains(date_marker),
            )
            .first()
        )
        if already_logged is None:
            db.add(
                NotificationLog(
                    user_id=current_user.id,
                    channel="in_app",
                    category="daily_ideas",
                    title="💡 3 Fresh AI Poster Ideas Unlocked!",
                    body=f"Today's competitor-researched poster ideas for {enriched.business_name} are ready in Poster Studio.",
                    data_json=json.dumps({"screen": "PosterGenerator", "date_key": enriched.date_key}),
                    status="sent",
                    is_read=False,
                )
            )
            db.commit()
        return res
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not generate daily AI poster ideas: {exc}",
        ) from exc
