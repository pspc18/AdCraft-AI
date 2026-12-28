import re
from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


INDIAN_PHONE_REGEX = re.compile(r"^[6-9]\d{9}$")


def validate_indian_phone(value: str) -> str:
    cleaned = re.sub(r"\D", "", value)
    if cleaned.startswith("91") and len(cleaned) == 12:
        cleaned = cleaned[2:]
    if not INDIAN_PHONE_REGEX.match(cleaned):
        raise ValueError("Enter a valid 10-digit Indian mobile number starting with 6-9.")
    return cleaned


# --- Auth Schemas ---

class SendOtpRequest(BaseModel):
    phone: str = Field(..., description="10-digit Indian mobile number")

    @field_validator("phone")
    @classmethod
    def check_phone(cls, v: str) -> str:
        return validate_indian_phone(v)


class SendOtpResponse(BaseModel):
    message: str
    phone: str
    account_exists: bool = False
    is_onboarded: bool = False
    business_name: Optional[str] = None
    delivery_channel: Literal["whatsapp", "mock"] = "whatsapp"
    otp_expires_in_seconds: int = 300
    resend_cooldown_seconds: int = 30


class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str = Field(..., min_length=4, max_length=6)

    @field_validator("phone")
    @classmethod
    def check_phone(cls, v: str) -> str:
        return validate_indian_phone(v)

    @field_validator("otp")
    @classmethod
    def check_otp_digits(cls, v: str) -> str:
        if not v.isdigit() or len(v) not in (4, 6):
            raise ValueError("OTP must be a 6-digit numeric code.")
        return v


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    phone: str
    is_onboarded: bool
    created_at: datetime


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    is_new_user: bool = False
    user: UserOut


# --- Business Profile Schemas ---

class BusinessProfileIn(BaseModel):
    business_name: str = Field(..., min_length=2, max_length=150)
    industry_category: str = Field(..., min_length=2, max_length=120)
    tagline: str = Field(default="", max_length=200)
    business_description: str = Field(default="", max_length=1200)
    products_services: str = Field(default="", max_length=1500)
    usp_highlights: str = Field(default="", max_length=800)
    customer_pain_points: str = Field(default="", max_length=800)
    price_or_offer_range: str = Field(default="", max_length=240)
    service_area: str = Field(default="", max_length=140)
    preferred_cta: str = Field(default="", max_length=120)
    trust_proof: str = Field(default="", max_length=260)
    primary_color: str = Field(default="#6366F1", max_length=20)
    secondary_color: str = Field(default="#F59E0B", max_length=20)
    target_audience: str = Field(default="Customers", max_length=220)
    default_language: Literal["Hindi", "Hinglish", "English"] = "Hinglish"
    brand_tone: Literal["Energetic", "Luxury", "Friendly", "Festive"] = "Energetic"
    store_address: str = Field(default="", max_length=250)
    whatsapp_number: str = Field(default="", max_length=20)
    instagram_or_website: str = Field(default="", max_length=200)


class BusinessProfileOut(BusinessProfileIn):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    logo_url: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class LogoUploadResponse(BaseModel):
    message: str
    logo_url: str


class OfferSuggestionItem(BaseModel):
    product: str
    offer: str
    tag: str = "AI Pick"


class OfferSuggestionsRequest(BaseModel):
    business_name: str = Field(..., min_length=1, max_length=150)
    industry_category: str = Field(..., min_length=2, max_length=80)
    tagline: str = Field(default="", max_length=200)
    language: str = Field(default="English", max_length=30)


class OfferSuggestionsResponse(BaseModel):
    suggestions: List[OfferSuggestionItem]
    cached: bool = False


class AiBusinessBriefRequest(BaseModel):
    business_name: str = Field(..., min_length=1, max_length=150)
    industry_category: str = Field(..., min_length=2, max_length=120)
    products_services: str = Field(default="", max_length=1200)
    business_description: str = Field(default="", max_length=1000)
    language: str = Field(default="English", max_length=30)


class AiBusinessBriefResponse(BaseModel):
    tagline: str = ""
    business_description: str = ""
    products_services: List[str] = Field(default_factory=list)
    usp_highlights: str = ""
    customer_pain_points: str = ""
    target_audience: str = ""
    price_or_offer_range: str = ""
    preferred_cta: str = ""
    trust_proof_suggestion: str = ""


class AiOverviewSuggestionsRequest(BaseModel):
    business_name: str = Field(..., min_length=2, max_length=150)
    industry_category: str = Field(default="", max_length=120)
    language: str = Field(default="English", max_length=30)


class AiOverviewSuggestionsResponse(BaseModel):
    suggestions: List[str] = Field(default_factory=list)


class AiGrammarCheckRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000)
    field_label: str = Field(default="Business Detail", max_length=120)
    business_name: str = Field(default="", max_length=150)
    language: str = Field(default="English", max_length=30)


class AiGrammarCheckResponse(BaseModel):
    corrected_text: str
    had_changes: bool = False
    summary: str = ""


class AiVoiceTranscribeResponse(BaseModel):
    text: str
    corrected_text: str
    language_detected: str = "English"


class DailyPosterIdeaItem(BaseModel):
    id: str
    badge: str = "AI IDEA"
    title: str
    summary: str
    prompt: str


class DailyPosterIdeasRequest(BaseModel):
    date_key: str = Field(..., min_length=8, max_length=20)
    business_name: str = Field(default="", max_length=150)
    industry_category: str = Field(default="", max_length=80)
    tagline: str = Field(default="", max_length=200)
    target_audience: str = Field(default="", max_length=120)
    language: str = Field(default="English", max_length=30)
    store_address: str = Field(default="", max_length=200)


class DailyPosterIdeasResponse(BaseModel):
    date_key: str
    ideas: List[DailyPosterIdeaItem]
    cached: bool = False


# --- AI Generation Schemas ---

class BannerGenerateRequest(BaseModel):
    campaign_title: str = Field(..., min_length=2, max_length=120)
    offer_text: str = Field(..., min_length=2, max_length=160)
    language: Literal["Hindi", "Hinglish", "English"] = "Hinglish"
    aspect_ratio: Literal["9:16", "1:1", "16:9", "4:5"] = "9:16"
    custom_instructions: str = Field(default="", max_length=600)
    visual_style: str = Field(default="auto", max_length=64)
    avoid_recent_titles: List[str] = Field(default_factory=list, max_length=20)
    slide_index: int = Field(default=0, ge=0, le=10)
    slide_total: int = Field(default=0, ge=0, le=10)


class VideoGenerateRequest(BaseModel):
    campaign_title: str = Field(..., min_length=2, max_length=120)
    offer_text: str = Field(..., min_length=2, max_length=200)
    language: Literal["Hindi", "Hinglish", "English"] = "Hinglish"
    aspect_ratio: Literal["9:16", "16:9", "1:1"] = "9:16"
    duration_seconds: int = Field(default=8, ge=3, le=32)
    generate_audio: bool = True
    custom_instructions: str = Field(default="", max_length=1600)
    scene_prompts: List[str] = Field(default_factory=list, max_length=4)
    ad_style: str = Field(default="auto", max_length=64)
    avoid_recent_titles: List[str] = Field(default_factory=list, max_length=20)


class VideoJobCreateResponse(BaseModel):
    job_id: str
    status: Literal["processing", "completed", "failed"]
    optimized_prompt: str
    voiceover_script: str
    model_used: str = ""
    is_demo: bool = False
    creative_style_id: str = ""
    creative_style_label: str = ""
    creative_angle_label: str = ""
    message: str


class VideoJobStatusResponse(BaseModel):
    job_id: str
    status: Literal["processing", "completed", "failed"]
    download_url: Optional[str] = None
    error: Optional[str] = None
    progress_message: Optional[str] = None
    optimized_prompt: Optional[str] = None
    voiceover_script: Optional[str] = None
    model_used: Optional[str] = None
    is_demo: bool = False


class AdScriptGenerateRequest(BaseModel):
    campaign_title: str = Field(..., min_length=2, max_length=120)
    offer_text: str = Field(..., min_length=2, max_length=200)
    language: Literal["Hindi", "Hinglish", "English"] = "Hinglish"
    duration_seconds: int = Field(default=24, ge=8, le=64)
    ad_style: str = Field(default="auto", max_length=64)
    custom_instructions: str = Field(default="", max_length=1400)
    avoid_recent_titles: List[str] = Field(default_factory=list, max_length=20)


class ScriptScene(BaseModel):
    scene_number: int = 1
    time_range: str
    role: str = ""
    visual: str
    spoken_line: str
    on_screen_text: str = ""
    audio_cue: str = ""
    veo_clip_prompt: str = ""


class RefineAdScriptRequest(BaseModel):
    headline: str = Field(default="", max_length=140)
    continuity_bible: str = Field(default="", max_length=1000)
    scenes: List[ScriptScene] = Field(..., min_length=1, max_length=4)
    instagram_caption: str = Field(default="", max_length=1200)
    hashtags: List[str] = Field(default_factory=list)
    language: Literal["Hindi", "Hinglish", "English"] = "Hinglish"
    ad_style: str = Field(default="auto", max_length=64)
    edit_instruction: str = Field(..., min_length=2, max_length=600)


class AdScriptGenerateResponse(BaseModel):
    headline: str
    hook: str
    alt_hooks: List[str] = Field(default_factory=list)
    strategic_edge: str = ""
    hook_psychology: str = ""
    continuity_bible: str = ""
    clip_duration_seconds: int = 8
    voiceover_script: str
    scenes: List[ScriptScene]
    veo_visual_prompt: str
    instagram_caption: str
    hashtags: List[str]
    model_used: str
    creative_style_id: str = ""
    creative_style_label: str = ""
    creative_angle_label: str = ""
    uniqueness_verified: bool = True


# --- Instagram Graph API Schemas ---

class InstagramConnectRequest(BaseModel):
    access_token: str = Field(..., min_length=20, max_length=1024)
    ig_user_id: str = Field(default="", max_length=64)


class InstagramStatusResponse(BaseModel):
    connected: bool
    ig_user_id: Optional[str] = None
    username: Optional[str] = None
    name: Optional[str] = None
    profile_picture_url: Optional[str] = None
    image_hosting_ready: bool = False
    oauth_configured: bool = False
    redirect_uri: Optional[str] = None
    source: Literal["none", "account", "env"] = "none"


class InstagramOAuthStartResponse(BaseModel):
    auth_url: str
    redirect_uri: str
    configured: bool = True


class InstagramPublishResponse(BaseModel):
    success: bool
    instagram_media_id: str
    permalink: Optional[str] = None
    placement: str
    slide_count: int = 1
    message: str


# --- Push Notification & FCM Schemas ---

class RegisterPushTokenRequest(BaseModel):
    token: str = Field(..., min_length=12, max_length=512)
    platform: Literal["android", "ios", "web"] = "android"
    token_type: Optional[Literal["fcm", "expo"]] = None
    device_name: str = Field(default="", max_length=120)


class UnregisterPushTokenRequest(BaseModel):
    token: Optional[str] = Field(default=None, max_length=512)


class NotificationItemOut(BaseModel):
    id: int
    channel: str
    category: str
    title: str
    body: str
    data: dict = Field(default_factory=dict)
    status: str
    is_read: bool
    created_at: datetime


class NotificationsListResponse(BaseModel):
    items: List[NotificationItemOut]
    unread_count: int
    push_configured: bool
    registered_devices: int


class MarkReadRequest(BaseModel):
    notification_ids: Optional[List[int]] = None


class TestPushResponse(BaseModel):
    success: bool
    sent: int = 0
    failed: int = 0
    total_tokens: int = 0
    push_configured: bool = False
    message: str


# --- Subscription & Plan Quota Schemas ---

class PlanFeaturesOut(BaseModel):
    ai_instagram_posts: bool = True
    ai_banner_studio: bool = False
    ai_script_studio: bool = False
    all_templates: bool = False
    custom_brand_theme: bool = False
    max_video_duration_seconds: int = 8
    ai_insta_dm_replies: bool = False
    ai_whatsapp_replies: bool = False
    meta_ads: bool = False
    brand_website: bool = False
    custom_domain: bool = False
    free_edits_per_video: int = 1
    ad_credit_inr: int = 0


class PlanCatalogItemOut(BaseModel):
    id: Literal["trial", "lite", "growth", "scale"]
    name: str
    price_inr: int
    price_display: str
    duration_days: int
    videos_limit: int
    images_limit: int
    free_edits_per_video: int
    ad_credit_inr: int = 0
    ad_credit_leads_note: Optional[str] = None
    badge: Optional[str] = None
    highlight_note: Optional[str] = None
    bullets: List[str]
    features: PlanFeaturesOut


class SubscriptionPaymentOut(BaseModel):
    id: int
    plan_id: str
    plan_name: str
    amount_inr: int
    amount_display: str
    duration_days: int
    invoice_code: str
    status: str
    created_at: datetime


class SubscriptionStatusResponse(BaseModel):
    plan_id: Literal["trial", "lite", "growth", "scale"]
    plan_name: str
    status: Literal["active", "expired"]
    is_trial: bool
    is_expired: bool
    requires_plan_upgrade: bool
    day_number: int
    duration_days: int
    days_remaining: int
    started_at: datetime
    expires_at: datetime
    videos_limit: int
    videos_used: int
    videos_remaining: int
    images_limit: int
    images_used: int
    images_remaining: int
    free_edits_per_video: int
    ad_credit_inr: int
    features: PlanFeaturesOut
    plans: List[PlanCatalogItemOut]
    payments: List[SubscriptionPaymentOut]


class SelectPlanRequest(BaseModel):
    plan_id: Literal["lite", "growth", "scale"]


# --- Auto-Pilot & Automated Scheduling Schemas ---

CadenceType = Literal["smart", "daily", "every_2_days", "every_3_days", "alternate_days", "weekly"]


class AutoPilotSettingsIn(BaseModel):
    enabled: bool = False
    auto_video_enabled: bool = True
    auto_poster_enabled: bool = True
    auto_banner_enabled: bool = False
    auto_instagram_post: bool = True

    # Separate Video Schedule (d-m-Y date, 12h hh:mm AM/PM time & own IG auto-post toggle)
    video_schedule_mode: Literal["auto", "custom"] = "auto"
    video_preferred_date: str = Field(default="", max_length=20)
    video_preferred_time: str = Field(default="07:00 PM", max_length=16)
    video_repeat_cadence: CadenceType = "every_2_days"
    video_auto_instagram_post: bool = True

    # Separate Images (Poster & Banner) Schedule (d-m-Y date, 12h hh:mm AM/PM time & own IG auto-post toggle)
    image_schedule_mode: Literal["auto", "custom"] = "auto"
    image_preferred_date: str = Field(default="", max_length=20)
    image_preferred_time: str = Field(default="11:30 AM", max_length=16)
    image_repeat_cadence: CadenceType = "daily"
    image_auto_instagram_post: bool = True

    timezone_name: str = Field(default="Asia/Kolkata", max_length=40)


class ScheduledAutoPostOut(BaseModel):
    id: int
    media_type: str
    aspect_ratio: str
    campaign_title: str
    offer_text: str
    scheduled_for: datetime
    scheduled_ist_label: str
    status: str
    retry_count: int = 0
    max_retries: int = 3
    auto_post_instagram: bool = True
    media_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    instagram_media_id: Optional[str] = None
    instagram_permalink: Optional[str] = None
    error_message: Optional[str] = None
    executed_at: Optional[datetime] = None


class UpcomingAutoPilotSlotOut(BaseModel):
    media_type: str  # "video" | "poster" | "banner"
    label: str
    scheduled_for: datetime
    scheduled_ist_label: str
    auto_instagram_post: bool = True


class AutoPilotOverviewResponse(BaseModel):
    settings: AutoPilotSettingsIn
    instagram_connected: bool
    instagram_username: Optional[str] = None
    plan_id: str
    plan_name: str
    videos_remaining: int
    images_remaining: int
    can_auto_banner: bool
    posted_count: int
    next_video_run_label: Optional[str] = None
    next_image_run_label: Optional[str] = None
    next_run_label: Optional[str] = None
    upcoming_slots: List[UpcomingAutoPilotSlotOut] = Field(default_factory=list)
    creations: List[ScheduledAutoPostOut] = Field(default_factory=list)
    message: Optional[str] = None


# --- Remote App Version & Update Control Schemas ---

class AppVersionCheckResponse(BaseModel):
    platform: str = "android"
    current_version: str = "1.0.0"
    current_version_code: int = 1
    latest_version: str = "1.0.0"
    latest_version_code: int = 1
    min_supported_version: str = "1.0.0"
    update_available: bool = False
    force_update: bool = False
    is_active: bool = True
    update_title: str = "New Update Available!"
    update_message: str = ""
    release_notes: List[str] = Field(default_factory=list)
    store_url: str = "https://play.google.com/store/apps/details?id=com.promoai.studio"
    updated_at: Optional[datetime] = None


class AdminAppVersionUpdateRequest(BaseModel):
    platform: Literal["android", "ios"] = "android"
    latest_version: str = Field(..., min_length=1, max_length=32)
    latest_version_code: int = Field(default=1, ge=1, le=999999)
    min_supported_version: str = Field(default="1.0.0", min_length=1, max_length=32)
    force_update: bool = False
    is_active: bool = True
    update_title: str = Field(default="New Update Available!", min_length=2, max_length=160)
    update_message: str = Field(default="", max_length=1000)
    release_notes: str = Field(default="", max_length=2000)
    store_url: str = Field(..., min_length=8, max_length=500)
    send_push_notification: bool = True


# --- Live Google Search Business Auto-Lookup Schemas ---

class GoogleBusinessLookupRequest(BaseModel):
    phone_number: Optional[str] = Field(default=None, max_length=32)
    business_name: Optional[str] = Field(default=None, max_length=140)
    city: Optional[str] = Field(default=None, max_length=100)
    language: str = Field(default="English", max_length=30)


class GoogleBusinessLookupResponse(BaseModel):
    found: bool = False
    match_source: Literal["phone_number", "brand_name", "not_found"] = "not_found"
    confidence: Literal["high", "medium", "low"] = "low"
    business_name: str = ""
    business_description: str = ""
    industry_category: str = ""
    products_services: List[str] = Field(default_factory=list)
    tagline: str = ""
    store_address: str = ""
    website: str = ""
    whatsapp_number: str = ""
    source_urls: List[str] = Field(default_factory=list)
    message: str = ""


class AiCategorySuggestionsRequest(BaseModel):
    business_name: str = Field(..., min_length=2, max_length=140)
    business_description: str = Field(default="", max_length=600)
    language: str = Field(default="English", max_length=30)


class AiCategorySuggestionItem(BaseModel):
    label: str
    short_tag: str = ""
    parent_category: str = "General Business"
    is_best_match: bool = False


class AiCategorySuggestionsResponse(BaseModel):
    primary_niche: str = ""
    best_parent_category: str = "General Business"
    suggestions: List[AiCategorySuggestionItem] = Field(default_factory=list)
    relevant_sectors: List[str] = Field(default_factory=list)
    business_models: List[str] = Field(default_factory=list)
    cached: bool = False
