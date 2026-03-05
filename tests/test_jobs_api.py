"""Tests for Jobs API — trigger endpoints + job status."""

import uuid

import pytest


@pytest.fixture()
async def project_with_id(client):
    resp = await client.post("/api/projects", json={"name": "Job Test"})
    return resp.json()["id"]


class TestTriggerIngestion:
    async def test_trigger_creates_job(self, client, project_with_id):
        resp = await client.post(f"/api/projects/{project_with_id}/ingest")
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_type"] == "ingest"
        assert body["status"] == "pending"

    async def test_trigger_404_for_missing_project(self, client):
        fake = uuid.uuid4()
        resp = await client.post(f"/api/projects/{fake}/ingest")
        assert resp.status_code == 404


class TestTriggerCuration:
    async def test_trigger_creates_job(self, client, project_with_id):
        resp = await client.post(f"/api/projects/{project_with_id}/curate")
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_type"] == "curate"

    async def test_trigger_404(self, client):
        fake = uuid.uuid4()
        resp = await client.post(f"/api/projects/{fake}/curate")
        assert resp.status_code == 404


class TestTriggerGeneration:
    async def test_trigger_creates_job(self, client, project_with_id):
        resp = await client.post(
            f"/api/projects/{project_with_id}/generate",
            json={"mode": "slideshow", "aspect_ratio": "9:16"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_type"] == "generate"

    async def test_trigger_404(self, client):
        fake = uuid.uuid4()
        resp = await client.post(
            f"/api/projects/{fake}/generate",
            json={"mode": "slideshow", "aspect_ratio": "9:16"},
        )
        assert resp.status_code == 404

    async def test_invalid_mode_422(self, client, project_with_id):
        resp = await client.post(
            f"/api/projects/{project_with_id}/generate",
            json={"mode": "bad_mode", "aspect_ratio": "9:16"},
        )
        assert resp.status_code == 422


class TestGetJob:
    async def test_get_existing_job(self, client, project_with_id):
        # Create a job first
        create_resp = await client.post(f"/api/projects/{project_with_id}/ingest")
        job_id = create_resp.json()["id"]

        resp = await client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == job_id

    async def test_get_nonexistent_job_404(self, client):
        fake = uuid.uuid4()
        resp = await client.get(f"/api/jobs/{fake}")
        assert resp.status_code == 404
