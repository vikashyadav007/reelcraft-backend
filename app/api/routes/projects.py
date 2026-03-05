import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.deps import get_db
from app.models.models import Project, Photo, Trip, User
from app.schemas.schemas import (
    ProjectCreate, ProjectResponse, PhotoResponse,
    TripResponse, PhotoSelectionUpdate,
)

router = APIRouter()

# For MVP, use a default user. In production, add auth middleware.
DEFAULT_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


async def ensure_default_user(db: AsyncSession):
    result = await db.execute(select(User).where(User.id == DEFAULT_USER_ID))
    user = result.scalar_one_or_none()
    if not user:
        user = User(id=DEFAULT_USER_ID, email="demo@reelcraft.ai", name="Demo User")
        db.add(user)
        await db.flush()
    return user


@router.post("/projects", response_model=ProjectResponse)
async def create_project(
    data: ProjectCreate,
    db: AsyncSession = Depends(get_db),
):
    await ensure_default_user(db)
    project = Project(
        user_id=DEFAULT_USER_ID,
        name=data.name,
        description=data.description,
    )
    db.add(project)
    await db.flush()
    await db.refresh(project)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        status=project.status,
        created_at=project.created_at,
        updated_at=project.updated_at,
        photo_count=0,
        trip_count=0,
    )


@router.get("/projects", response_model=list[ProjectResponse])
async def list_projects(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Project).where(Project.user_id == DEFAULT_USER_ID).order_by(Project.created_at.desc())
    )
    projects = result.scalars().all()
    responses = []
    for p in projects:
        photo_count = (await db.execute(
            select(func.count()).select_from(Photo).where(Photo.project_id == p.id)
        )).scalar()
        trip_count = (await db.execute(
            select(func.count()).select_from(Trip).where(Trip.project_id == p.id)
        )).scalar()
        responses.append(ProjectResponse(
            id=p.id,
            name=p.name,
            description=p.description,
            status=p.status,
            created_at=p.created_at,
            updated_at=p.updated_at,
            photo_count=photo_count,
            trip_count=trip_count,
        ))
    return responses


@router.get("/projects/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    photo_count = (await db.execute(
        select(func.count()).select_from(Photo).where(Photo.project_id == project_id)
    )).scalar()
    trip_count = (await db.execute(
        select(func.count()).select_from(Trip).where(Trip.project_id == project_id)
    )).scalar()

    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        status=project.status,
        created_at=project.created_at,
        updated_at=project.updated_at,
        photo_count=photo_count,
        trip_count=trip_count,
    )


@router.get("/projects/{project_id}/photos", response_model=list[PhotoResponse])
async def list_photos(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Photo).where(Photo.project_id == project_id).order_by(Photo.taken_at.asc().nullslast(), Photo.created_at.asc())
    )
    return result.scalars().all()


@router.get("/projects/{project_id}/trips", response_model=list[TripResponse])
async def list_trips(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Trip).where(Trip.project_id == project_id).order_by(Trip.start_date.asc().nullslast())
    )
    return result.scalars().all()


@router.get("/projects/{project_id}/curated", response_model=list[PhotoResponse])
async def get_curated_photos(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Photo)
        .where(Photo.project_id == project_id, Photo.is_selected == True)
        .order_by(Photo.selection_rank.asc().nullslast(), Photo.composite_score.desc().nullslast())
    )
    return result.scalars().all()


@router.put("/projects/{project_id}/curated")
async def update_curated_selection(
    project_id: uuid.UUID,
    data: PhotoSelectionUpdate,
    db: AsyncSession = Depends(get_db),
):
    # Add photos
    for photo_id in data.photo_ids_add:
        result = await db.execute(
            select(Photo).where(Photo.id == photo_id, Photo.project_id == project_id)
        )
        photo = result.scalar_one_or_none()
        if photo:
            photo.is_selected = True
            photo.user_override = True

    # Remove photos
    for photo_id in data.photo_ids_remove:
        result = await db.execute(
            select(Photo).where(Photo.id == photo_id, Photo.project_id == project_id)
        )
        photo = result.scalar_one_or_none()
        if photo:
            photo.is_selected = False
            photo.user_override = True

    await db.flush()
    return {"message": "Selection updated"}
