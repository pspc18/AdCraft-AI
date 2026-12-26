from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "PromoAI Studio API"
    API_V1_PREFIX: str = "/api"

    # Auth & JWT
    JWT_SECRET: str = "dev-secret-change-in-production-9f2c8a1b"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 10080  # 7 days
    MOCK_OTP: str = "1234"

    # Super Admin Web Console Credentials
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = "AdCraft@2026"
    ADMIN_JWT_EXPIRE_HOURS: int = 24

    # WhatsApp OTP (Chatway Gateway)
    WHATSAPP_OTP_ENABLED: bool = True
    OTP_EXPIRE_MINUTES: int = 5
    OTP_RESEND_COOLDOWN_SECONDS: int = 60
    CHATWAY_API_URL: str = "https://int.chatway.in/api/send-msg"
    CHATWAY_USERNAME: str = ""
    CHATWAY_TOKEN: str = ""

    # Firebase Cloud Messaging (FCM HTTP v1)
    FIREBASE_PROJECT_ID: str = "coaching-firebase-cb2b5"
    FIREBASE_SERVICE_ACCOUNT_PATH: str = "storage/firebase/service-account.json"
    FIREBASE_SERVICE_ACCOUNT_JSON: str = ""
    CRON_SECRET: str = "adcraft_cron_secure_2026"

    # Database
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'promo_ai.db').as_posix()}"

    # Provider Routing ("fal" or "google")
    VIDEO_PROVIDER: str = "google"
    BANNER_PROVIDER: str = "google"

    # fal.ai (Google Veo 3 + Ideogram v3 / FLUX Pro)
    FAL_KEY: str = ""
    FAL_VIDEO_MODEL: str = "fal-ai/veo3/fast"
    FAL_BANNER_MODEL: str = "fal-ai/ideogram/v3"

    # Google Gemini / Veo / Imagen (Developer API or Vertex AI)
    GEMINI_API_KEY: str = ""
    USE_VERTEX_AI: bool = False
    GOOGLE_CLOUD_PROJECT: str = ""
    GOOGLE_CLOUD_LOCATION: str = "us-central1"

    GEMINI_TEXT_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TTS_MODEL: str = "gemini-3.8-flash-lite-tts"
    GEMINI_TTS_VOICE: str = "Kore"
    VEO_VIDEO_MODEL: str = "gemini-omni-1.2-flash"
    VEO_RESOLUTION: str = "720p"
    VEO_DURATION_SECONDS: int = 10
    VEO_GENERATE_AUDIO: bool = True
    IMAGEN_MODEL: str = "gemini-3.1-flash-image"
    ENABLE_DEMO_FALLBACK: bool = False

    # AI Studio Cost & Rate-Limit Optimization
    USE_LLM_PROMPT_EXPANSION: bool = False
    AI_SCRIPT_COOLDOWN_SECONDS: int = 8
    AI_BANNER_COOLDOWN_SECONDS: int = 12
    AI_VIDEO_COOLDOWN_SECONDS: int = 25
    AI_CACHE_TTL_SECONDS: int = 1800

    # Storage (Hybrid: only logos persist; temp videos are deleted right after download)
    STORAGE_DIR: Path = BASE_DIR / "storage"
    LOGOS_DIR: Path = BASE_DIR / "storage" / "logos"
    TEMP_VIDEOS_DIR: Path = BASE_DIR / "storage" / "temp_videos"
    TEMP_IG_DIR: Path = BASE_DIR / "storage" / "temp_ig"
    AUTOPILOT_MEDIA_DIR: Path = BASE_DIR / "storage" / "autopilot_media"
    TEMP_VIDEO_TTL_SECONDS: int = 1800  # 30 minutes fallback cleanup

    # Instagram Graph API & 1-Click Meta Unified Login OAuth
    INSTAGRAM_GRAPH_VERSION: str = "v22.0"
    META_APP_ID: str = ""
    META_APP_SECRET: str = ""
    META_LOGIN_CONFIG_ID: str = ""
    META_REDIRECT_URI: str = ""
    INSTAGRAM_ACCOUNT_ID: str = ""
    INSTAGRAM_ACCESS_TOKEN: str = ""
    PUBLIC_BASE_URL: str = ""
    IMGBB_API_KEY: str = ""

    # CORS
    CORS_ORIGINS: str = "*"

    @property
    def cors_origins_list(self) -> List[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    settings.LOGOS_DIR.mkdir(parents=True, exist_ok=True)
    settings.TEMP_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    settings.TEMP_IG_DIR.mkdir(parents=True, exist_ok=True)
    settings.AUTOPILOT_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    return settings
