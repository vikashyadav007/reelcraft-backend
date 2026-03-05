from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.api.routes import upload, projects, jobs

settings = get_settings()

app = FastAPI(
    title="ReelCraft API",
    description="AI Photo Curation & Reel Generation Platform",
    version="0.1.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL, "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(upload.router, prefix="/api", tags=["Upload"])
app.include_router(projects.router, prefix="/api", tags=["Projects"])
app.include_router(jobs.router, prefix="/api", tags=["Jobs"])


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "ReelCraft API"}


@app.on_event("startup")
async def startup():
    from app.core.deps import engine
    from app.models.base import Base
    import app.models.models  # noqa: F401 — register all models with Base
    # Create tables on startup (dev only — use Alembic in production)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
