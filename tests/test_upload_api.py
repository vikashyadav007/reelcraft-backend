"""Tests for the file upload endpoint."""

import io
import uuid
from unittest.mock import patch, MagicMock

import pytest
from PIL import Image


def _make_jpeg_bytes(width: int = 100, height: int = 100) -> bytes:
    """Create a minimal valid JPEG in memory."""
    img = Image.new("RGB", (width, height), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture()
async def project_id_for_upload(client):
    resp = await client.post("/api/projects", json={"name": "Upload Test"})
    return resp.json()["id"]


class TestUploadPhotos:
    @patch("app.api.routes.upload.StorageService")
    async def test_upload_single_image(self, MockStorage, client, project_id_for_upload):
        mock_svc = MagicMock()
        mock_svc.upload_photo.return_value = "projects/p/originals/a.jpg"
        mock_svc.upload_thumbnail.return_value = "projects/p/thumbnails/a.jpg"
        MockStorage.return_value = mock_svc

        jpeg = _make_jpeg_bytes()
        resp = await client.post(
            f"/api/projects/{project_id_for_upload}/upload",
            files=[("files", ("photo.jpg", jpeg, "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["photos_uploaded"] == 1
        mock_svc.upload_photo.assert_called_once()

    @patch("app.api.routes.upload.StorageService")
    async def test_skips_non_image_files(self, MockStorage, client, project_id_for_upload):
        mock_svc = MagicMock()
        MockStorage.return_value = mock_svc

        resp = await client.post(
            f"/api/projects/{project_id_for_upload}/upload",
            files=[("files", ("readme.txt", b"hello", "text/plain"))],
        )
        assert resp.status_code == 200
        assert resp.json()["photos_uploaded"] == 0
        mock_svc.upload_photo.assert_not_called()

    @patch("app.api.routes.upload.StorageService")
    async def test_upload_to_nonexistent_project(self, MockStorage, client):
        fake = uuid.uuid4()
        jpeg = _make_jpeg_bytes()
        resp = await client.post(
            f"/api/projects/{fake}/upload",
            files=[("files", ("photo.jpg", jpeg, "image/jpeg"))],
        )
        assert resp.status_code == 404

    @patch("app.api.routes.upload.StorageService")
    async def test_upload_multiple_images(self, MockStorage, client, project_id_for_upload):
        mock_svc = MagicMock()
        mock_svc.upload_photo.return_value = "projects/p/originals/x.jpg"
        mock_svc.upload_thumbnail.return_value = "projects/p/thumbnails/x.jpg"
        MockStorage.return_value = mock_svc

        jpeg = _make_jpeg_bytes()
        resp = await client.post(
            f"/api/projects/{project_id_for_upload}/upload",
            files=[
                ("files", ("a.jpg", jpeg, "image/jpeg")),
                ("files", ("b.jpg", jpeg, "image/jpeg")),
            ],
        )
        assert resp.status_code == 200
        assert resp.json()["photos_uploaded"] == 2
