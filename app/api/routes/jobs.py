import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.deps import get_db
from app.models.models import Job, Project, Reel
from app.schemas.schemas import JobResponse, ReelGenerateRequest, ReelResponse
from app.services.storage import StorageService

router = APIRouter()


@router.post("/projects/{project_id}/ingest", response_model=JobResponse)
async def trigger_ingestion(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    job = Job(project_id=project_id, job_type="ingest")
    db.add(job)
    await db.flush()
    await db.refresh(job)

    # Trigger Celery task
    from workers.tasks import run_ingestion
    task = run_ingestion.delay(str(project_id), str(job.id))
    job.celery_task_id = task.id
    await db.flush()

    project.status = "ingesting"
    await db.flush()

    return job


@router.post("/projects/{project_id}/curate", response_model=JobResponse)
async def trigger_curation(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    job = Job(project_id=project_id, job_type="curate")
    db.add(job)
    await db.flush()
    await db.refresh(job)

    from workers.tasks import run_curation
    task = run_curation.delay(str(project_id), str(job.id))
    job.celery_task_id = task.id
    await db.flush()

    return job


@router.post("/projects/{project_id}/generate", response_model=JobResponse)
async def trigger_generation(
    project_id: uuid.UUID,
    data: ReelGenerateRequest,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Create reel record
    reel = Reel(
        project_id=project_id,
        mode=data.mode.value,
        aspect_ratio=data.aspect_ratio.value,
        music_track=data.music_track,
        music_mood=data.music_mood,
        intro_text=data.intro_text,
        show_date_stamps=data.show_date_stamps,
        show_location_labels=data.show_location_labels,
        photo_order=[str(pid) for pid in data.photo_order] if data.photo_order else None,
    )
    db.add(reel)
    await db.flush()
    await db.refresh(reel)

    job = Job(project_id=project_id, job_type="generate")
    db.add(job)
    await db.flush()
    await db.refresh(job)

    from workers.tasks import run_generation
    task = run_generation.delay(str(project_id), str(job.id), str(reel.id))
    job.celery_task_id = task.id
    await db.flush()

    project.status = "generating"
    await db.flush()

    return job


@router.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/projects/{project_id}/reels", response_model=list[ReelResponse])
async def list_reels(project_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Reel).where(Reel.project_id == project_id).order_by(Reel.created_at.desc())
    )
    return result.scalars().all()


@router.get("/projects/{project_id}/reel/{reel_id}/download")
async def download_reel(
    project_id: uuid.UUID,
    reel_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Reel).where(Reel.id == reel_id, Reel.project_id == project_id)
    )
    reel = result.scalar_one_or_none()
    if not reel or not reel.s3_key:
        raise HTTPException(status_code=404, detail="Reel not found or not ready")

    storage = StorageService()
    download_url = storage.get_download_url(reel.s3_key)
    return {"download_url": download_url}
