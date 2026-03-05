import uuid
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List
from PIL import Image
import io

from app.core.deps import get_db
from app.models.models import Project, Photo, User
from app.schemas.schemas import UploadResponse
from app.services.storage import StorageService

router = APIRouter()


@router.post("/projects/{project_id}/upload", response_model=UploadResponse)
async def upload_photos(
    project_id: uuid.UUID,
    files: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    # Verify project exists
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageService()
    uploaded_count = 0

    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            continue

        file_bytes = await file.read()

        # Get image dimensions
        try:
            img = Image.open(io.BytesIO(file_bytes))
            width, height = img.size
        except Exception:
            width, height = None, None

        # Upload original to S3
        s3_key = storage.upload_photo(file_bytes, str(project_id), file.filename)

        # Create photo record
        photo_id = uuid.uuid4()
        photo = Photo(
            id=photo_id,
            project_id=project_id,
            filename=file.filename,
            s3_key=s3_key,
            file_size=len(file_bytes),
            width=width,
            height=height,
            mime_type=file.content_type,
        )
        db.add(photo)

        # Generate and upload thumbnail
        try:
            thumb_key = storage.upload_thumbnail(file_bytes, str(project_id), str(photo_id))
            photo.s3_thumbnail_key = thumb_key
        except Exception:
            pass

        uploaded_count += 1

    await db.flush()

    return UploadResponse(
        project_id=project_id,
        photos_uploaded=uploaded_count,
        message=f"Successfully uploaded {uploaded_count} photos",
    )
