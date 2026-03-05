"""Tests for Pydantic schemas — validation, defaults, enum enforcement."""

import uuid
from datetime import datetime

import pytest
from pydantic import ValidationError

from app.schemas.schemas import (
    ProjectCreate,
    ProjectResponse,
    ReelGenerateRequest,
    ReelModeEnum,
    AspectRatioEnum,
    PhotoSelectionUpdate,
    JobResponse,
    JobStatusEnum,
)


# ---- ProjectCreate ----

class TestProjectCreate:
    def test_defaults(self):
        p = ProjectCreate()
        assert p.name == "Untitled Project"
        assert p.description is None

    def test_custom_name(self):
        p = ProjectCreate(name="My Trip")
        assert p.name == "My Trip"

    def test_with_description(self):
        p = ProjectCreate(name="Trip", description="A great trip")
        assert p.description == "A great trip"


# ---- ReelGenerateRequest ----

class TestReelGenerateRequest:
    def test_defaults(self):
        r = ReelGenerateRequest()
        assert r.mode == ReelModeEnum.slideshow
        assert r.aspect_ratio == AspectRatioEnum.portrait
        assert r.music_track is None
        assert r.show_date_stamps is False
        assert r.photo_order is None

    def test_slideshow_mode(self):
        r = ReelGenerateRequest(mode="slideshow")
        assert r.mode == ReelModeEnum.slideshow

    def test_ai_enhanced_mode(self):
        r = ReelGenerateRequest(mode="ai_enhanced")
        assert r.mode == ReelModeEnum.ai_enhanced

    def test_all_aspect_ratios(self):
        for val in ["9:16", "1:1", "16:9"]:
            r = ReelGenerateRequest(aspect_ratio=val)
            assert r.aspect_ratio.value == val

    def test_invalid_mode_raises(self):
        with pytest.raises(ValidationError):
            ReelGenerateRequest(mode="invalid_mode")

    def test_invalid_aspect_ratio_raises(self):
        with pytest.raises(ValidationError):
            ReelGenerateRequest(aspect_ratio="4:3")

    def test_full_params(self):
        pid = uuid.uuid4()
        r = ReelGenerateRequest(
            mode="slideshow",
            aspect_ratio="1:1",
            music_track="track1.mp3",
            music_mood="happy",
            intro_text="Hello!",
            show_date_stamps=True,
            show_location_labels=True,
            photo_order=[pid],
        )
        assert r.intro_text == "Hello!"
        assert r.photo_order == [pid]


# ---- PhotoSelectionUpdate ----

class TestPhotoSelectionUpdate:
    def test_defaults_are_empty(self):
        ps = PhotoSelectionUpdate()
        assert ps.photo_ids_add == []
        assert ps.photo_ids_remove == []

    def test_with_uuids(self):
        a, b = uuid.uuid4(), uuid.uuid4()
        ps = PhotoSelectionUpdate(photo_ids_add=[a], photo_ids_remove=[b])
        assert ps.photo_ids_add == [a]
        assert ps.photo_ids_remove == [b]


# ---- JobResponse ----

class TestJobResponse:
    def test_valid_job(self):
        j = JobResponse(
            id=uuid.uuid4(),
            job_type="ingest",
            status="pending",
            progress=0.0,
            result=None,
            error=None,
            created_at=datetime.utcnow(),
        )
        assert j.status == JobStatusEnum.pending

    def test_invalid_status_raises(self):
        with pytest.raises(ValidationError):
            JobResponse(
                id=uuid.uuid4(),
                job_type="ingest",
                status="unknown",
                progress=0.0,
                result=None,
                error=None,
                created_at=datetime.utcnow(),
            )
