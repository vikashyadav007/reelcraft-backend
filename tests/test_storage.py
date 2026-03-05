"""Unit tests for StorageService (S3 operations mocked)."""

import io
from unittest.mock import patch, MagicMock

import pytest
from PIL import Image


def _jpeg_bytes(w: int = 200, h: int = 200) -> bytes:
    img = Image.new("RGB", (w, h), "blue")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture()
def mock_s3():
    with patch("app.services.storage.get_s3_client") as mock_get, \
         patch("app.services.storage.get_settings") as mock_settings:
        s3 = MagicMock()
        mock_get.return_value = s3
        settings = MagicMock()
        settings.S3_BUCKET = "test-bucket"
        mock_settings.return_value = settings
        yield s3


class TestStorageService:
    def test_upload_photo(self, mock_s3):
        from app.services.storage import StorageService
        svc = StorageService()
        key = svc.upload_photo(b"img-bytes", "proj-1", "photo.jpg")

        assert key.startswith("projects/proj-1/originals/")
        assert key.endswith(".jpg")
        mock_s3.put_object.assert_called_once()
        call_kwargs = mock_s3.put_object.call_args[1]
        assert call_kwargs["Bucket"] == "test-bucket"
        assert call_kwargs["Body"] == b"img-bytes"

    def test_upload_thumbnail(self, mock_s3):
        from app.services.storage import StorageService
        svc = StorageService()
        jpeg = _jpeg_bytes()
        key = svc.upload_thumbnail(jpeg, "proj-1", "photo-id-1")

        assert key == "projects/proj-1/thumbnails/photo-id-1.jpg"
        mock_s3.put_object.assert_called_once()
        call_kwargs = mock_s3.put_object.call_args[1]
        assert call_kwargs["ContentType"] == "image/jpeg"

    def test_upload_reel(self, mock_s3):
        from app.services.storage import StorageService
        svc = StorageService()
        key = svc.upload_reel(b"video-bytes", "proj-1", "reel-1")

        assert key == "projects/proj-1/reels/reel-1.mp4"
        call_kwargs = mock_s3.put_object.call_args[1]
        assert call_kwargs["ContentType"] == "video/mp4"

    def test_get_download_url(self, mock_s3):
        mock_s3.generate_presigned_url.return_value = "https://s3/signed-url"
        from app.services.storage import StorageService
        svc = StorageService()
        url = svc.get_download_url("some/key.mp4", expiry=600)

        mock_s3.generate_presigned_url.assert_called_once_with(
            "get_object",
            Params={"Bucket": "test-bucket", "Key": "some/key.mp4"},
            ExpiresIn=600,
        )
        assert url == "https://s3/signed-url"

    def test_download_file(self, mock_s3):
        body_mock = MagicMock()
        body_mock.read.return_value = b"file-content"
        mock_s3.get_object.return_value = {"Body": body_mock}

        from app.services.storage import StorageService
        svc = StorageService()
        data = svc.download_file("some/key.jpg")

        assert data == b"file-content"
        mock_s3.get_object.assert_called_once_with(
            Bucket="test-bucket", Key="some/key.jpg"
        )

    def test_delete_file(self, mock_s3):
        from app.services.storage import StorageService
        svc = StorageService()
        svc.delete_file("some/key.jpg")

        mock_s3.delete_object.assert_called_once_with(
            Bucket="test-bucket", Key="some/key.jpg"
        )

    def test_ensure_bucket_creates_if_missing(self, mock_s3):
        mock_s3.head_bucket.side_effect = Exception("not found")
        from app.services.storage import StorageService
        StorageService()

        mock_s3.create_bucket.assert_called_once_with(Bucket="test-bucket")
