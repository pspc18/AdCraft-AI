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


class BusinessProfile(Base):
    __tablename__ = "business_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)

    # Step 1: Basic Identity
    business_name = Column(String(150), nullable=False)
    industry_category = Column(String(80), nullable=False)
    tagline = Column(String(200), default="", nullable=False)

    # Step 2: Visual Branding
    primary_color = Column(String(20), default="#6366F1", nullable=False)
    secondary_color = Column(String(20), default="#F59E0B", nullable=False)
    logo_path = Column(String(300), nullable=True)

    # Step 3: Marketing Context
    target_audience = Column(String(120), default="Youth", nullable=False)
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
