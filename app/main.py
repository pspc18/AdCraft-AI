from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import Base, engine
from app import models as _models  # noqa: F401 - ensure all SQLAlchemy tables register
from app.routers import admin, app_version, auth, autopilot, business, generate, instagram, legal, notifications, samples, subscription
from app.services.autopilot_service import (
    ensure_autopilot_columns,
    get_scheduler_health,
    start_autopilot_background_scheduler,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

settings = get_settings()

# Create SQLite tables for MVP & safely add any new columns on existing DBs
Base.metadata.create_all(bind=engine)
ensure_autopilot_columns()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_autopilot_background_scheduler()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="AI-powered 9:16 Reels Video & Marketing Banner Generator MVP",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(legal.router)
app.include_router(admin.admin_page_router)
app.include_router(app_version.router, prefix=settings.API_V1_PREFIX)
app.include_router(admin.router, prefix=settings.API_V1_PREFIX)
app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(business.router, prefix=settings.API_V1_PREFIX)
app.include_router(generate.router, prefix=settings.API_V1_PREFIX)
app.include_router(samples.router, prefix=settings.API_V1_PREFIX)
app.include_router(instagram.router, prefix=settings.API_V1_PREFIX)
app.include_router(notifications.router, prefix=settings.API_V1_PREFIX)
app.include_router(subscription.router, prefix=settings.API_V1_PREFIX)
app.include_router(autopilot.router, prefix=settings.API_V1_PREFIX)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "autopilot_scheduler": get_scheduler_health(),
    }
