"""Tests for the Projects CRUD API endpoints."""

import uuid

import pytest


@pytest.fixture()
async def created_project(client):
    """Helper: create a project and return the response body."""
    resp = await client.post("/api/projects", json={"name": "Test Project"})
    assert resp.status_code == 200
    return resp.json()


class TestCreateProject:
    async def test_create_with_defaults(self, client):
        resp = await client.post("/api/projects", json={})
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "Untitled Project"
        assert body["status"] == "created"
        assert body["photo_count"] == 0

    async def test_create_with_name(self, client):
        resp = await client.post(
            "/api/projects", json={"name": "My Trip", "description": "Bali 2025"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "My Trip"
        assert body["description"] == "Bali 2025"


class TestListProjects:
    async def test_empty_list(self, client):
        resp = await client.get("/api/projects")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_returns_created_projects(self, client, created_project):
        resp = await client.get("/api/projects")
        assert resp.status_code == 200
        projects = resp.json()
        assert len(projects) >= 1
        assert any(p["id"] == created_project["id"] for p in projects)


class TestGetProject:
    async def test_get_existing(self, client, created_project):
        pid = created_project["id"]
        resp = await client.get(f"/api/projects/{pid}")
        assert resp.status_code == 200
        assert resp.json()["id"] == pid

    async def test_get_nonexistent_returns_404(self, client):
        fake = uuid.uuid4()
        resp = await client.get(f"/api/projects/{fake}")
        assert resp.status_code == 404


class TestListPhotosAndTrips:
    async def test_list_photos_empty(self, client, created_project):
        pid = created_project["id"]
        resp = await client.get(f"/api/projects/{pid}/photos")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_list_trips_empty(self, client, created_project):
        pid = created_project["id"]
        resp = await client.get(f"/api/projects/{pid}/trips")
        assert resp.status_code == 200
        assert resp.json() == []


class TestCuratedSelection:
    async def test_get_curated_empty(self, client, created_project):
        pid = created_project["id"]
        resp = await client.get(f"/api/projects/{pid}/curated")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_update_curated_selection(self, client, created_project):
        pid = created_project["id"]
        resp = await client.put(
            f"/api/projects/{pid}/curated",
            json={"photo_ids_add": [], "photo_ids_remove": []},
        )
        assert resp.status_code == 200
        assert resp.json()["message"] == "Selection updated"
