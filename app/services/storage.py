import io
import uuid
from PIL import Image
from app.core.config import get_settings
from app.core.deps import get_s3_client

settings = get_settings()


class StorageService:
    def __init__(self):
        self.s3 = get_s3_client()
        self.bucket = settings.S3_BUCKET
        self._ensure_bucket()

    def _ensure_bucket(self):
        try:
            self.s3.head_bucket(Bucket=self.bucket)
        except Exception:
            self.s3.create_bucket(Bucket=self.bucket)

    def upload_photo(self, file_bytes: bytes, project_id: str, filename: str) -> str:
        ext = filename.rsplit(".", 1)[-1] if "." in filename else "jpg"
        key = f"projects/{project_id}/originals/{uuid.uuid4()}.{ext}"
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=file_bytes,
            ContentType=f"image/{ext}",
        )
        return key

    def upload_thumbnail(self, file_bytes: bytes, project_id: str, photo_id: str) -> str:
        key = f"projects/{project_id}/thumbnails/{photo_id}.jpg"
        img = Image.open(io.BytesIO(file_bytes))
        img.thumbnail((400, 400), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=buffer.getvalue(),
            ContentType="image/jpeg",
        )
        return key

    def upload_reel(self, file_bytes: bytes, project_id: str, reel_id: str) -> str:
        key = f"projects/{project_id}/reels/{reel_id}.mp4"
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=file_bytes,
            ContentType="video/mp4",
        )
        return key

    def get_download_url(self, key: str, expiry: int = 3600) -> str:
        return self.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expiry,
        )

    def download_file(self, key: str) -> bytes:
        response = self.s3.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read()

    def delete_file(self, key: str):
        self.s3.delete_object(Bucket=self.bucket, Key=key)
