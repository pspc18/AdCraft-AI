from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String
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
