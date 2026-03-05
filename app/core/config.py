from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # App
    APP_NAME: str = "ReelCraft"
    SECRET_KEY: str = "change-me-in-production"
    DEBUG: bool = True
    FRONTEND_URL: str = "http://localhost:3000"
    BACKEND_URL: str = "http://localhost:8000"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://reelcraft:reelcraft@localhost:5432/reelcraft"
    DATABASE_URL_SYNC: str = "postgresql://reelcraft:reelcraft@localhost:5432/reelcraft"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # S3 / MinIO
    S3_ENDPOINT: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET: str = "reelcraft"
    S3_REGION: str = "us-east-1"

    # External APIs
    RUNWAY_API_KEY: str = ""
    LUMA_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""

    # ML Settings
    MAX_PHOTOS_PER_PROJECT: int = 500
    CURATION_TOP_N: int = 20
    AI_HERO_SHOTS: int = 5
    DUPLICATE_THRESHOLD: float = 0.92

    # Reel defaults
    DEFAULT_PHOTO_DURATION: float = 3.0
    DEFAULT_TRANSITION_DURATION: float = 0.4
    DEFAULT_OUTPUT_WIDTH: int = 1080
    DEFAULT_OUTPUT_HEIGHT: int = 1920

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
