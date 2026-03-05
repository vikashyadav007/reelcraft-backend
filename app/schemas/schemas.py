from pydantic import BaseModel, EmailStr
from typing import Optional
from uuid import UUID
from datetime import datetime
from enum import Enum


# ---- Enums ----

class JobStatusEnum(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class ReelModeEnum(str, Enum):
    slideshow = "slideshow"
    ai_enhanced = "ai_enhanced"


class AspectRatioEnum(str, Enum):
    portrait = "9:16"
    square = "1:1"
    landscape = "16:9"


# ---- User ----

class UserCreate(BaseModel):
    email: str
    name: Optional[str] = None
    password: str


class UserResponse(BaseModel):
    id: UUID
    email: str
    name: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


# ---- Project ----

class ProjectCreate(BaseModel):
    name: Optional[str] = "Untitled Project"
    description: Optional[str] = None


class ProjectResponse(BaseModel):
    id: UUID
    name: str
    description: Optional[str]
    status: str
    created_at: datetime
    updated_at: datetime
    photo_count: Optional[int] = 0
    trip_count: Optional[int] = 0

    class Config:
        from_attributes = True


# ---- Trip ----

class TripResponse(BaseModel):
    id: UUID
    name: Optional[str]
    location_label: Optional[str]
    start_date: Optional[datetime]
    end_date: Optional[datetime]
    center_lat: Optional[float]
    center_lon: Optional[float]
    photo_count: int

    class Config:
        from_attributes = True


# ---- Photo ----

class PhotoResponse(BaseModel):
    id: UUID
    filename: str
    s3_key: str
    s3_thumbnail_key: Optional[str]
    width: Optional[int]
    height: Optional[int]
    taken_at: Optional[datetime]
    latitude: Optional[float]
    longitude: Optional[float]
    camera_model: Optional[str]
    scene_type: Optional[str]
    face_count: int = 0
    technical_score: Optional[float]
    aesthetic_score: Optional[float]
    face_score: Optional[float]
    composite_score: Optional[float]
    is_selected: bool = False
    is_hero_shot: bool = False
    is_duplicate: bool = False
    trip_id: Optional[UUID]

    class Config:
        from_attributes = True


class PhotoSelectionUpdate(BaseModel):
    photo_ids_add: list[UUID] = []
    photo_ids_remove: list[UUID] = []


# ---- Job ----

class JobResponse(BaseModel):
    id: UUID
    job_type: str
    status: JobStatusEnum
    progress: float
    result: Optional[dict]
    error: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


# ---- Reel ----

class ReelGenerateRequest(BaseModel):
    mode: ReelModeEnum = ReelModeEnum.slideshow
    aspect_ratio: AspectRatioEnum = AspectRatioEnum.portrait
    music_track: Optional[str] = None
    music_mood: Optional[str] = None
    intro_text: Optional[str] = None
    show_date_stamps: bool = False
    show_location_labels: bool = False
    photo_order: Optional[list[UUID]] = None


class ReelResponse(BaseModel):
    id: UUID
    s3_key: Optional[str]
    mode: str
    aspect_ratio: str
    duration: Optional[float]
    music_track: Optional[str]
    intro_text: Optional[str]
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


# ---- Upload ----

class UploadResponse(BaseModel):
    project_id: UUID
    photos_uploaded: int
    message: str
