import sys
import uuid
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

# ---------------------------------------------------------------------------
# Mock workers.tasks BEFORE importing the app (it imports Celery/Redis)
# ---------------------------------------------------------------------------
_mock_tasks = MagicMock()
_mock_tasks.run_ingestion.delay.return_value = MagicMock(id="mock-celery-task-id")
_mock_tasks.run_curation.delay.return_value = MagicMock(id="mock-celery-task-id")
_mock_tasks.run_generation.delay.return_value = MagicMock(id="mock-celery-task-id")
sys.modules["workers"] = MagicMock()
sys.modules["workers.tasks"] = _mock_tasks

from app.models.base import Base
import app.models.models  # noqa: F401 — register models with Base
from app.main import app as fastapi_app
from app.core.deps import get_db


# ---------------------------------------------------------------------------
# Async SQLite engine (in-memory)
# ---------------------------------------------------------------------------
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture()
async def db_engine():
    engine = create_async_engine(TEST_DATABASE_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture()
async def db_session(db_engine):
    session_factory = async_sessionmaker(
        db_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with session_factory() as session:
        yield session


@pytest.fixture()
async def client(db_engine):
    """FastAPI test client with DB dependency override."""
    session_factory = async_sessionmaker(
        db_engine, class_=AsyncSession, expire_on_commit=False
    )

    async def _override_get_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    fastapi_app.dependency_overrides[get_db] = _override_get_db

    transport = ASGITransport(app=fastapi_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    fastapi_app.dependency_overrides.clear()


@pytest.fixture()
def project_id():
    """A fixed UUID useful for parameterised helpers."""
    return uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
