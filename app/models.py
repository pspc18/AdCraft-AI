from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    phone = Column(String(15), unique=True, index=True, nullable=False)
    is_onboarded = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    business_profile = relationship(
        "BusinessProfile",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    instagram_connection = relationship(
        "InstagramConnection",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    push_tokens = relationship(
        "DevicePushToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    notification_logs = relationship(
        "NotificationLog",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    subscription = relationship(
        "UserSubscription",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    subscription_payments = relationship(
        "SubscriptionPayment",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    autopilot_settings = relationship(
        "AutoPilotSettings",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    scheduled_autoposts = relationship(
        "ScheduledAutoPost",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    creative_history = relationship(
        "CreativeHistory",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class BusinessProfile(Base):
    __tablename__ = "business_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)

    # Step 1: Basic Identity (supports ANY infinite business niche!)
    business_name = Column(String(150), nullable=False)
    industry_category = Column(String(120), nullable=False)
    tagline = Column(String(200), default="", nullable=False)
    business_description = Column(Text, default="", nullable=False)

    # Rich Agency Brief for AI Video, Poster, Banner & Auto-Pilot Engine
    products_services = Column(Text, default="", nullable=False)
    usp_highlights = Column(Text, default="", nullable=False)
    customer_pain_points = Column(Text, default="", nullable=False)
    price_or_offer_range = Column(String(240), default="", nullable=False)
    service_area = Column(String(140), default="", nullable=False)
    preferred_cta = Column(String(120), default="", nullable=False)
    trust_proof = Column(String(260), default="", nullable=False)

    # Step 2: Visual Branding
    primary_color = Column(String(20), default="#6366F1", nullable=False)
    secondary_color = Column(String(20), default="#F59E0B", nullable=False)
    logo_path = Column(String(300), nullable=True)

    # Step 3: Marketing Context
    target_audience = Column(String(220), default="Customers", nullable=False)
    default_language = Column(String(30), default="Hinglish", nullable=False)
    brand_tone = Column(String(50), default="Energetic", nullable=False)

    # Step 4: CTA & Contact Info
    store_address = Column(String(250), default="", nullable=False)
    whatsapp_number = Column(String(20), default="", nullable=False)
    instagram_or_website = Column(String(200), default="", nullable=False)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user = relationship("User", back_populates="business_profile")


class InstagramConnection(Base):
    __tablename__ = "instagram_connections"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)

    ig_user_id = Column(String(64), nullable=False)
    access_token = Column(String(1024), nullable=False)
    username = Column(String(120), default="", nullable=False)
    name = Column(String(180), default="", nullable=False)
    profile_picture_url = Column(String(500), default="", nullable=False)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user = relationship("User", back_populates="instagram_connection")


class OtpVerification(Base):
    __tablename__ = "otp_verifications"

    id = Column(Integer, primary_key=True, index=True)
    phone = Column(String(15), index=True, nullable=False)
    otp_code = Column(String(10), nullable=False)
    delivery_channel = Column(String(20), default="whatsapp", nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    is_used = Column(Boolean, default=False, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class DevicePushToken(Base):
    __tablename__ = "device_push_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    token_hash = Column(String(64), index=True, nullable=False)
    token = Column(String(512), nullable=False)
    token_type = Column(String(20), default="fcm", nullable=False)  # "fcm" | "expo"
    platform = Column(String(20), default="android", nullable=False)  # "android" | "ios" | "web"
    device_name = Column(String(120), default="", nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    last_used_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="push_tokens")


class NotificationLog(Base):
    __tablename__ = "notification_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True)
    channel = Column(String(20), default="fcm", nullable=False)  # "fcm" | "expo" | "whatsapp"
    category = Column(String(40), default="general", nullable=False)
    title = Column(String(200), default="", nullable=False)
    body = Column(Text, default="", nullable=False)
    data_json = Column(Text, default="{}", nullable=False)
    status = Column(String(20), default="sent", nullable=False)  # "sent" | "failed" | "skipped"
    is_read = Column(Boolean, default=False, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="notification_logs")


class UserSubscription(Base):
    __tablename__ = "user_subscriptions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True, nullable=False)
    plan_id = Column(String(20), default="trial", nullable=False)  # "trial" | "lite" | "growth" | "scale"
    status = Column(String(20), default="active", nullable=False)  # "active" | "expired"
    started_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)

    videos_limit = Column(Integer, default=1, nullable=False)
    videos_used = Column(Integer, default=0, nullable=False)
    images_limit = Column(Integer, default=2, nullable=False)
    images_used = Column(Integer, default=0, nullable=False)
    free_edits_per_video = Column(Integer, default=1, nullable=False)
    ad_credit_inr = Column(Integer, default=0, nullable=False)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user = relationship("User", back_populates="subscription")


class SubscriptionPayment(Base):
    __tablename__ = "subscription_payments"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    plan_id = Column(String(20), nullable=False)
    plan_name = Column(String(60), nullable=False)
    amount_inr = Column(Integer, nullable=False)
    duration_days = Column(Integer, default=28, nullable=False)
    invoice_code = Column(String(40), nullable=False)
    status = Column(String(20), default="Paid", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="subscription_payments")


class AutoPilotSettings(Base):
    __tablename__ = "autopilot_settings"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True, nullable=False)
    enabled = Column(Boolean, default=False, nullable=False)
    auto_video_enabled = Column(Boolean, default=True, nullable=False)
    auto_poster_enabled = Column(Boolean, default=True, nullable=False)
    auto_banner_enabled = Column(Boolean, default=False, nullable=False)
    auto_instagram_post = Column(Boolean, default=True, nullable=False)

    schedule_mode = Column(String(20), default="auto", nullable=False)  # "auto" | "custom"
    preferred_date = Column(String(20), default="", nullable=False)  # "DD-MM-YYYY"
    preferred_time = Column(String(16), default="07:00 PM", nullable=False)  # "hh:mm AM/PM" (IST)
    repeat_cadence = Column(String(20), default="smart", nullable=False)
    timezone_name = Column(String(40), default="Asia/Kolkata", nullable=False)

    # Separate Video & Images (Poster/Banner) Auto-Pilot schedule configurations
    video_schedule_mode = Column(String(20), default="auto", nullable=False)  # "auto" | "custom"
    video_preferred_date = Column(String(20), default="", nullable=False)  # "DD-MM-YYYY"
    video_preferred_time = Column(String(16), default="07:00 PM", nullable=False)  # "hh:mm AM/PM"
    video_repeat_cadence = Column(String(20), default="every_2_days", nullable=False)
    video_auto_instagram_post = Column(Boolean, default=True, nullable=False)

    image_schedule_mode = Column(String(20), default="auto", nullable=False)  # "auto" | "custom"
    image_preferred_date = Column(String(20), default="", nullable=False)  # "DD-MM-YYYY"
    image_preferred_time = Column(String(16), default="11:30 AM", nullable=False)  # "hh:mm AM/PM"
    image_repeat_cadence = Column(String(20), default="daily", nullable=False)
    image_auto_instagram_post = Column(Boolean, default=True, nullable=False)

    # Just-in-time next execution timestamps (no pre-created future rows!)
    video_next_run_at = Column(DateTime(timezone=True), nullable=True)
    image_next_run_at = Column(DateTime(timezone=True), nullable=True)
    video_run_index = Column(Integer, default=0, nullable=False)
    image_run_index = Column(Integer, default=0, nullable=False)

    last_run_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user = relationship("User", back_populates="autopilot_settings")


class ScheduledAutoPost(Base):
    __tablename__ = "scheduled_autoposts"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    media_type = Column(String(20), nullable=False)  # "video" | "poster" | "banner"
    aspect_ratio = Column(String(10), default="9:16", nullable=False)
    campaign_title = Column(String(160), nullable=False)
    offer_text = Column(String(200), default="", nullable=False)
    caption = Column(Text, default="", nullable=False)
    scheduled_for = Column(DateTime(timezone=True), index=True, nullable=False)
    status = Column(String(25), default="queued", nullable=False)  # queued|generating|posted|generated_only|failed|cancelled
    retry_count = Column(Integer, default=0, nullable=False)
    max_retries = Column(Integer, default=3, nullable=False)
    next_retry_at = Column(DateTime(timezone=True), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    media_path = Column(String(400), nullable=True)
    thumbnail_path = Column(String(400), nullable=True)
    instagram_media_id = Column(String(80), nullable=True)
    instagram_permalink = Column(String(400), nullable=True)
    error_message = Column(Text, nullable=True)
    executed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="scheduled_autoposts")


class CreativeHistory(Base):
    """
    Persistent per-user Creative Anti-Repetition & Diversity ledger.
    Stores every script, video, poster, banner, and daily idea ever generated for a user
    (both Auto-Pilot and manual Studio runs) so no script, hook, visual pattern, persona,
    or layout archetype is EVER repeated back-to-back or recycled verbatim.
    """
    __tablename__ = "creative_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    media_type = Column(String(24), index=True, nullable=False)  # "video" | "script" | "poster" | "banner" | "daily_idea"
    style_id = Column(String(64), default="", nullable=False)
    angle_id = Column(String(64), default="", nullable=False)
    persona_id = Column(String(64), default="", nullable=False)
    headline = Column(String(220), default="", nullable=False)
    hook_line = Column(String(420), default="", nullable=False)
    script_excerpt = Column(Text, default="", nullable=False)
    fingerprint = Column(String(64), index=True, nullable=False)
    keywords_csv = Column(String(500), default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)

    user = relationship("User", back_populates="creative_history")


class AppVersionConfig(Base):
    """
    Remote mobile App Version & Force/Optional Update configuration managed from
    the Super Admin Panel. Controls whether users see 'Update Now' only (force)
    or 'Update Now' + 'Update Later' (optional), plus the exact Play Store URL.
    """
    __tablename__ = "app_version_configs"

    id = Column(Integer, primary_key=True, index=True)
    platform = Column(String(20), unique=True, index=True, nullable=False, default="android")
    latest_version = Column(String(32), default="1.0.0", nullable=False)
    latest_version_code = Column(Integer, default=1, nullable=False)
    min_supported_version = Column(String(32), default="1.0.0", nullable=False)
    force_update = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    update_title = Column(String(160), default="New Update Available!", nullable=False)
    update_message = Column(
        Text,
        default="A newer version of AdCraft AI Studio is ready with fresh features, faster AI generation, and improvements.",
        nullable=False,
    )
    release_notes = Column(
        Text,
        default="Fresh AI Creative Styles with zero-repeat protection\nInstagram Multi-Image Carousel (2/2, 4/4) posting\nFaster performance & smoother studio experience",
        nullable=False,
    )
    store_url = Column(
        String(500),
        default="https://play.google.com/store/apps/details?id=com.promoai.studio",
        nullable=False,
    )
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
