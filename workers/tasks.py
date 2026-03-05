import uuid
from workers.celery_app import celery_app
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from app.core.config import get_settings
from app.models.models import Job, JobStatus, Project, Photo, Reel

settings = get_settings()

# Sync engine for Celery workers (Celery doesn't support async)
sync_engine = create_engine(settings.DATABASE_URL_SYNC)
SyncSession = sessionmaker(bind=sync_engine)


def update_job_progress(job_id: str, progress: float, status: str = None):
    with SyncSession() as session:
        job = session.query(Job).filter(Job.id == uuid.UUID(job_id)).first()
        if job:
            job.progress = progress
            if status:
                job.status = status
            session.commit()


@celery_app.task(bind=True, name="run_ingestion")
def run_ingestion(self, project_id: str, job_id: str):
    """Run the photo ingestion pipeline: EXIF extraction, trip detection, face detection."""
    try:
        update_job_progress(job_id, 0, "processing")

        from app.ml.ingest import IngestPipeline
        pipeline = IngestPipeline()
        pipeline.run(project_id, job_id)

        update_job_progress(job_id, 100, "completed")

        with SyncSession() as session:
            project = session.query(Project).filter(Project.id == uuid.UUID(project_id)).first()
            if project:
                project.status = "ingested"
                session.commit()

    except Exception as e:
        with SyncSession() as session:
            job = session.query(Job).filter(Job.id == uuid.UUID(job_id)).first()
            if job:
                job.status = JobStatus.FAILED
                job.error = str(e)
                session.commit()
        raise


@celery_app.task(bind=True, name="run_curation")
def run_curation(self, project_id: str, job_id: str):
    """Run the AI photo curation pipeline: scoring, duplicate detection, selection."""
    try:
        update_job_progress(job_id, 0, "processing")

        from app.ml.curate import CurationPipeline
        pipeline = CurationPipeline()
        pipeline.run(project_id, job_id)

        update_job_progress(job_id, 100, "completed")

        with SyncSession() as session:
            project = session.query(Project).filter(Project.id == uuid.UUID(project_id)).first()
            if project:
                project.status = "curated"
                session.commit()

    except Exception as e:
        with SyncSession() as session:
            job = session.query(Job).filter(Job.id == uuid.UUID(job_id)).first()
            if job:
                job.status = JobStatus.FAILED
                job.error = str(e)
                session.commit()
        raise


@celery_app.task(bind=True, name="run_generation")
def run_generation(self, project_id: str, job_id: str, reel_id: str):
    """Run the reel generation pipeline."""
    try:
        update_job_progress(job_id, 0, "processing")

        with SyncSession() as session:
            reel = session.query(Reel).filter(Reel.id == uuid.UUID(reel_id)).first()
            if not reel:
                raise ValueError("Reel not found")

            mode = reel.mode

        if mode == "ai_enhanced":
            from app.ml.ai_video import AIVideoPipeline
            pipeline = AIVideoPipeline()
        else:
            from app.ml.slideshow import SlideshowPipeline
            pipeline = SlideshowPipeline()

        pipeline.run(project_id, job_id, reel_id)

        update_job_progress(job_id, 100, "completed")

        with SyncSession() as session:
            project = session.query(Project).filter(Project.id == uuid.UUID(project_id)).first()
            if project:
                project.status = "completed"
                session.commit()

    except Exception as e:
        with SyncSession() as session:
            job = session.query(Job).filter(Job.id == uuid.UUID(job_id)).first()
            if job:
                job.status = JobStatus.FAILED
                job.error = str(e)
                session.commit()
        raise
