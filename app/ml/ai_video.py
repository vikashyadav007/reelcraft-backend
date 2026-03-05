"""
AI-Enhanced Reel Generation Pipeline for ReelCraft.

Creates hybrid reels combining AI-generated video clips (hero shots via
Runway Gen-4 Turbo or Luma AI) with Ken Burns slideshow segments for
remaining photos.  All segments are stitched together with FFmpeg,
including crossfade transitions, music, and optional text overlays.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.models.models import Photo, Reel, Job, JobStatus, AspectRatio
from app.services.storage import StorageService

logger = logging.getLogger(__name__)

settings = get_settings()

# ---------------------------------------------------------------------------
# Sync DB session (Celery workers are synchronous)
# ---------------------------------------------------------------------------
_sync_engine = create_engine(settings.DATABASE_URL_SYNC)
SyncSession = sessionmaker(bind=_sync_engine)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RUNWAY_API_BASE = "https://api.dev.runwayml.com/v1"
LUMA_API_BASE = "https://api.lumalabs.ai/dream-machine/v1"

# Runway Gen-4 Turbo generates ~10 s clips from a single image.
RUNWAY_CLIP_DURATION_SEC = 10
# How long we wait for a single generation task to finish before giving up.
GENERATION_POLL_TIMEOUT_SEC = 300
GENERATION_POLL_INTERVAL_SEC = 5

# Retry configuration for transient API failures.
MAX_API_RETRIES = 3
RETRY_BACKOFF_BASE_SEC = 2.0

# FFmpeg defaults (can be overridden from Reel / Settings).
DEFAULT_PHOTO_DURATION = settings.DEFAULT_PHOTO_DURATION
DEFAULT_TRANSITION_DURATION = settings.DEFAULT_TRANSITION_DURATION
DEFAULT_OUTPUT_FPS = 30


class AIVideoPipeline:
    """Orchestrates AI-enhanced reel generation."""

    def __init__(self) -> None:
        self.storage = StorageService()
        self._runway_key: str = settings.RUNWAY_API_KEY
        self._luma_key: str = settings.LUMA_API_KEY
        self._ai_available: bool = bool(self._runway_key or self._luma_key)

    # ------------------------------------------------------------------
    # Public entry point (called from Celery task)
    # ------------------------------------------------------------------
    def run(self, project_id: str, job_id: str, reel_id: str) -> None:
        """Execute the full AI-enhanced reel generation pipeline."""
        with SyncSession() as session:
            reel = session.query(Reel).filter(Reel.id == uuid.UUID(reel_id)).first()
            if not reel:
                raise ValueError(f"Reel {reel_id} not found")

            # Resolve output dimensions from aspect ratio.
            out_w, out_h = self._resolve_dimensions(reel.aspect_ratio)

            # Gather the ordered list of selected photos.
            photos = self._load_photos(session, project_id, reel)

            if not photos:
                raise ValueError("No selected photos found for this reel")

        if not self._ai_available:
            logger.warning(
                "Neither RUNWAY_API_KEY nor LUMA_API_KEY is configured. "
                "Falling back to slideshow-only mode for all photos."
            )

        # Create a temp working directory that gets cleaned up automatically.
        work_dir = tempfile.mkdtemp(prefix="reelcraft_ai_")
        try:
            self._update_progress(job_id, 5.0)

            # -- Step 1: Download photos to local disk ----------------------
            local_photos = self._download_photos(photos, work_dir, job_id)

            # -- Step 2: Separate hero vs. regular photos -------------------
            hero_photos, regular_photos = self._split_hero_and_regular(
                photos, local_photos
            )

            # -- Step 3: Generate AI video clips for hero shots -------------
            hero_clips = self._generate_hero_clips(
                hero_photos, work_dir, out_w, out_h, job_id
            )

            # -- Step 4: Generate Ken Burns segments for remaining photos ---
            slideshow_clips = self._generate_slideshow_clips(
                regular_photos, work_dir, out_w, out_h, job_id
            )

            # -- Step 5: Build ordered clip list matching photo_order -------
            ordered_clips = self._merge_clip_lists(
                photos, hero_clips, slideshow_clips
            )

            if not ordered_clips:
                raise RuntimeError("No clips were generated; cannot produce reel")

            self._update_progress(job_id, 70.0)

            # -- Step 6: Stitch all clips with crossfade transitions --------
            stitched_path = os.path.join(work_dir, "stitched.mp4")
            self._stitch_clips(ordered_clips, stitched_path, out_w, out_h)
            self._update_progress(job_id, 80.0)

            # -- Step 7: Add music track (if configured) --------------------
            with SyncSession() as session:
                reel = session.query(Reel).filter(
                    Reel.id == uuid.UUID(reel_id)
                ).first()
                music_track = reel.music_track if reel else None
                intro_text = reel.intro_text if reel else None
                show_dates = reel.show_date_stamps if reel else False
                show_locations = reel.show_location_labels if reel else False

            final_path = os.path.join(work_dir, "final.mp4")

            if music_track:
                music_path = self._download_music(music_track, work_dir)
                with_music_path = os.path.join(work_dir, "with_music.mp4")
                self._add_music(stitched_path, music_path, with_music_path)
                current_path = with_music_path
            else:
                current_path = stitched_path

            # -- Step 8: Burn text overlays if requested --------------------
            if intro_text or show_dates or show_locations:
                overlay_path = os.path.join(work_dir, "overlay.mp4")
                self._add_text_overlays(
                    current_path,
                    overlay_path,
                    intro_text=intro_text,
                    show_dates=show_dates,
                    show_locations=show_locations,
                    photos=photos,
                    out_w=out_w,
                    out_h=out_h,
                )
                current_path = overlay_path

            # Copy the final artefact to a stable path.
            shutil.copy2(current_path, final_path)
            self._update_progress(job_id, 90.0)

            # -- Step 9: Upload to S3 and update DB -------------------------
            with open(final_path, "rb") as f:
                video_bytes = f.read()

            s3_key = self.storage.upload_reel(video_bytes, project_id, reel_id)

            duration = self._probe_duration(final_path)

            with SyncSession() as session:
                reel = session.query(Reel).filter(
                    Reel.id == uuid.UUID(reel_id)
                ).first()
                if reel:
                    reel.s3_key = s3_key
                    reel.duration = duration
                    reel.status = "completed"
                    session.commit()

            self._update_progress(job_id, 100.0)
            logger.info("AI-enhanced reel %s generated successfully", reel_id)

        except Exception:
            # Mark reel as failed so the frontend can display the error.
            with SyncSession() as session:
                reel = session.query(Reel).filter(
                    Reel.id == uuid.UUID(reel_id)
                ).first()
                if reel:
                    reel.status = "failed"
                    session.commit()
            raise
        finally:
            # Always clean up the working directory.
            shutil.rmtree(work_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_dimensions(aspect_ratio) -> tuple[int, int]:
        """Return (width, height) for the given aspect ratio enum."""
        if aspect_ratio == AspectRatio.LANDSCAPE:
            return 1920, 1080
        if aspect_ratio == AspectRatio.SQUARE:
            return 1080, 1080
        # Default: portrait 9:16
        return settings.DEFAULT_OUTPUT_WIDTH, settings.DEFAULT_OUTPUT_HEIGHT

    @staticmethod
    def _load_photos(session, project_id: str, reel: Reel) -> list[Photo]:
        """Return selected photos in the order defined by the reel."""
        base_query = (
            session.query(Photo)
            .filter(
                Photo.project_id == uuid.UUID(project_id),
                Photo.is_selected.is_(True),
            )
        )
        photos_by_id = {str(p.id): p for p in base_query.all()}

        # Respect explicit ordering if available.
        if reel.photo_order:
            ordered = []
            for pid in reel.photo_order:
                pid_str = str(pid)
                if pid_str in photos_by_id:
                    ordered.append(photos_by_id[pid_str])
            # Append any selected photos not in photo_order (safety net).
            seen = {str(p.id) for p in ordered}
            for pid, photo in photos_by_id.items():
                if pid not in seen:
                    ordered.append(photo)
            return ordered

        # Fallback: order by selection_rank then composite_score desc.
        return (
            base_query
            .order_by(
                Photo.selection_rank.asc().nullslast(),
                Photo.composite_score.desc().nullslast(),
            )
            .all()
        )

    def _download_photos(
        self,
        photos: list[Photo],
        work_dir: str,
        job_id: str,
    ) -> dict[str, str]:
        """Download all photos from S3 into *work_dir*.

        Returns a mapping of ``photo_id -> local_file_path``.
        """
        local_map: dict[str, str] = {}
        total = len(photos)
        for idx, photo in enumerate(photos):
            ext = Path(photo.s3_key).suffix or ".jpg"
            local_path = os.path.join(work_dir, f"photo_{idx:04d}{ext}")
            raw = self.storage.download_file(photo.s3_key)
            with open(local_path, "wb") as fp:
                fp.write(raw)
            local_map[str(photo.id)] = local_path

            # Progress: downloading occupies 5-20%
            pct = 5.0 + (15.0 * (idx + 1) / total)
            self._update_progress(job_id, pct)

        return local_map

    @staticmethod
    def _split_hero_and_regular(
        photos: list[Photo],
        local_map: dict[str, str],
    ) -> tuple[list[tuple[Photo, str]], list[tuple[Photo, str]]]:
        """Partition photos into hero shots and regular shots.

        Hero shots are limited to ``settings.AI_HERO_SHOTS`` (max 5) and must
        have ``is_hero_shot=True``.  They are sorted by ``composite_score``
        descending so the best photos are prioritised for AI generation.
        """
        max_heroes = settings.AI_HERO_SHOTS

        heroes: list[tuple[Photo, str]] = []
        regulars: list[tuple[Photo, str]] = []

        # First pass: collect hero candidates.
        hero_candidates = sorted(
            [p for p in photos if p.is_hero_shot],
            key=lambda p: (p.composite_score or 0.0),
            reverse=True,
        )
        hero_ids = {str(p.id) for p in hero_candidates[:max_heroes]}

        for photo in photos:
            pid = str(photo.id)
            local_path = local_map.get(pid)
            if local_path is None:
                continue
            if pid in hero_ids:
                heroes.append((photo, local_path))
            else:
                regulars.append((photo, local_path))

        return heroes, regulars

    # ------------------------------------------------------------------
    # AI clip generation (Runway / Luma)
    # ------------------------------------------------------------------

    def _generate_hero_clips(
        self,
        hero_photos: list[tuple[Photo, str]],
        work_dir: str,
        out_w: int,
        out_h: int,
        job_id: str,
    ) -> dict[str, str]:
        """Generate AI video clips for hero shots.

        Returns a mapping of ``photo_id -> local_clip_path``.
        Falls back to Ken Burns for individual photos when AI generation fails.
        """
        clips: dict[str, str] = {}

        if not hero_photos:
            return clips

        if not self._ai_available:
            # No API keys -- produce Ken Burns clips instead.
            for photo, local_path in hero_photos:
                clip_path = os.path.join(
                    work_dir, f"hero_{photo.id}_kb.mp4"
                )
                self._generate_ken_burns_clip(
                    local_path, clip_path, RUNWAY_CLIP_DURATION_SEC, out_w, out_h
                )
                clips[str(photo.id)] = clip_path
            return clips

        total = len(hero_photos)
        for idx, (photo, local_path) in enumerate(hero_photos):
            pid = str(photo.id)

            # Check for a cached clip in S3 to avoid re-generating.
            cache_key = (
                f"projects/{photo.project_id}/ai_clips/{photo.id}.mp4"
            )
            cached_path = self._try_download_cached_clip(cache_key, work_dir, pid)
            if cached_path:
                logger.info("Using cached AI clip for photo %s", pid)
                clips[pid] = cached_path
                continue

            clip_path = os.path.join(work_dir, f"hero_{pid}.mp4")

            try:
                if self._runway_key:
                    self._generate_runway_clip(local_path, clip_path, out_w, out_h)
                elif self._luma_key:
                    self._generate_luma_clip(local_path, clip_path, out_w, out_h)
                else:
                    raise RuntimeError("No AI API key available")

                # Cache the generated clip in S3 for future runs.
                with open(clip_path, "rb") as fp:
                    self.storage.s3.put_object(
                        Bucket=self.storage.bucket,
                        Key=cache_key,
                        Body=fp.read(),
                        ContentType="video/mp4",
                    )

                clips[pid] = clip_path

            except Exception as exc:
                logger.warning(
                    "AI generation failed for photo %s, falling back to "
                    "Ken Burns: %s",
                    pid,
                    exc,
                )
                fallback_path = os.path.join(work_dir, f"hero_{pid}_kb.mp4")
                self._generate_ken_burns_clip(
                    local_path, fallback_path,
                    RUNWAY_CLIP_DURATION_SEC, out_w, out_h,
                )
                clips[pid] = fallback_path

            # Progress: hero generation occupies 20-50%
            pct = 20.0 + (30.0 * (idx + 1) / total)
            self._update_progress(job_id, pct)

        return clips

    def _try_download_cached_clip(
        self, s3_key: str, work_dir: str, photo_id: str
    ) -> Optional[str]:
        """Return local path if a cached clip exists in S3, else None."""
        try:
            data = self.storage.download_file(s3_key)
            if data and len(data) > 0:
                local_path = os.path.join(work_dir, f"cached_{photo_id}.mp4")
                with open(local_path, "wb") as fp:
                    fp.write(data)
                return local_path
        except Exception:
            return None
        return None

    # ------ Runway Gen-4 Turbo ------

    def _generate_runway_clip(
        self,
        image_path: str,
        output_path: str,
        out_w: int,
        out_h: int,
    ) -> None:
        """Call Runway Gen-4 Turbo image-to-video API and poll until complete.

        Runway workflow:
        1. POST /image_to_video  -> returns a task id
        2. GET  /tasks/{id}      -> poll until status is SUCCEEDED
        3. Download the output video URL
        4. Re-encode to target resolution/fps if needed
        """
        import base64

        with open(image_path, "rb") as fp:
            image_b64 = base64.b64encode(fp.read()).decode()

        mime = "image/jpeg"
        if image_path.lower().endswith(".png"):
            mime = "image/png"
        elif image_path.lower().endswith(".webp"):
            mime = "image/webp"

        data_uri = f"data:{mime};base64,{image_b64}"

        # Determine Runway aspect ratio string.
        runway_ratio = self._runway_aspect_ratio(out_w, out_h)

        payload = {
            "promptImage": data_uri,
            "model": "gen4_turbo",
            "duration": RUNWAY_CLIP_DURATION_SEC,
            "ratio": runway_ratio,
            "watermark": False,
        }

        task_id = self._runway_create_task(payload)
        video_url = self._runway_poll_task(task_id)
        self._download_video(video_url, output_path)

        # Re-encode to exact target dimensions and constant frame rate.
        self._reencode_clip(output_path, out_w, out_h)

    def _runway_create_task(self, payload: dict) -> str:
        """Submit a generation task to Runway and return the task id."""
        for attempt in range(1, MAX_API_RETRIES + 1):
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{RUNWAY_API_BASE}/image_to_video",
                        headers={
                            "Authorization": f"Bearer {self._runway_key}",
                            "Content-Type": "application/json",
                            "X-Runway-Version": "2024-11-06",
                        },
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    task_id = data.get("id")
                    if not task_id:
                        raise RuntimeError(
                            f"Runway did not return a task id: {data}"
                        )
                    logger.info("Runway task created: %s", task_id)
                    return task_id
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 500, 502, 503) and attempt < MAX_API_RETRIES:
                    wait = RETRY_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
                    logger.warning(
                        "Runway API returned %s, retrying in %.1fs (attempt %d/%d)",
                        exc.response.status_code, wait, attempt, MAX_API_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(
                    f"Runway API error {exc.response.status_code}: "
                    f"{exc.response.text}"
                ) from exc
            except httpx.RequestError as exc:
                if attempt < MAX_API_RETRIES:
                    wait = RETRY_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
                    logger.warning(
                        "Runway request error, retrying in %.1fs: %s", wait, exc
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Runway request error: {exc}") from exc

        raise RuntimeError("Runway task creation failed after all retries")

    def _runway_poll_task(self, task_id: str) -> str:
        """Poll Runway until the task completes. Returns the video URL."""
        deadline = time.monotonic() + GENERATION_POLL_TIMEOUT_SEC

        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.get(
                        f"{RUNWAY_API_BASE}/tasks/{task_id}",
                        headers={
                            "Authorization": f"Bearer {self._runway_key}",
                            "X-Runway-Version": "2024-11-06",
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
            except Exception as exc:
                logger.warning("Error polling Runway task %s: %s", task_id, exc)
                time.sleep(GENERATION_POLL_INTERVAL_SEC)
                continue

            status = data.get("status", "").upper()

            if status == "SUCCEEDED":
                output = data.get("output", [])
                if isinstance(output, list) and output:
                    return output[0]
                raise RuntimeError(
                    f"Runway task succeeded but returned no output: {data}"
                )

            if status in ("FAILED", "CANCELLED"):
                failure = data.get("failure", "unknown reason")
                raise RuntimeError(
                    f"Runway task {task_id} {status}: {failure}"
                )

            # Still running (PENDING / RUNNING / THROTTLED).
            logger.debug("Runway task %s status: %s", task_id, status)
            time.sleep(GENERATION_POLL_INTERVAL_SEC)

        raise TimeoutError(
            f"Runway task {task_id} did not complete within "
            f"{GENERATION_POLL_TIMEOUT_SEC}s"
        )

    @staticmethod
    def _runway_aspect_ratio(w: int, h: int) -> str:
        """Map pixel dimensions to Runway's ratio string."""
        ratio = w / h
        if ratio > 1.5:
            return "16:9"
        if ratio < 0.75:
            return "9:16"
        return "1:1"

    # ------ Luma AI (fallback) ------

    def _generate_luma_clip(
        self,
        image_path: str,
        output_path: str,
        out_w: int,
        out_h: int,
    ) -> None:
        """Call Luma AI Dream Machine image-to-video and poll until complete.

        Luma workflow:
        1. POST /generations  -> returns generation object with id
        2. GET  /generations/{id}  -> poll until state is "completed"
        3. Download the video from the returned assets URL
        4. Re-encode to target resolution
        """
        import base64

        with open(image_path, "rb") as fp:
            image_b64 = base64.b64encode(fp.read()).decode()

        mime = "image/jpeg"
        if image_path.lower().endswith(".png"):
            mime = "image/png"

        data_uri = f"data:{mime};base64,{image_b64}"

        luma_ratio = self._luma_aspect_ratio(out_w, out_h)

        payload = {
            "prompt": "Subtle cinematic motion, gentle parallax, smooth camera movement",
            "keyframes": {
                "frame0": {
                    "type": "image",
                    "url": data_uri,
                }
            },
            "aspect_ratio": luma_ratio,
            "loop": False,
        }

        gen_id = self._luma_create_generation(payload)
        video_url = self._luma_poll_generation(gen_id)
        self._download_video(video_url, output_path)
        self._reencode_clip(output_path, out_w, out_h)

    def _luma_create_generation(self, payload: dict) -> str:
        """Submit a generation request to Luma AI, return generation id."""
        for attempt in range(1, MAX_API_RETRIES + 1):
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{LUMA_API_BASE}/generations",
                        headers={
                            "Authorization": f"Bearer {self._luma_key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                        },
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    gen_id = data.get("id")
                    if not gen_id:
                        raise RuntimeError(
                            f"Luma did not return a generation id: {data}"
                        )
                    logger.info("Luma generation created: %s", gen_id)
                    return gen_id
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 500, 502, 503) and attempt < MAX_API_RETRIES:
                    wait = RETRY_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
                    logger.warning(
                        "Luma API returned %s, retrying in %.1fs (attempt %d/%d)",
                        exc.response.status_code, wait, attempt, MAX_API_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(
                    f"Luma API error {exc.response.status_code}: "
                    f"{exc.response.text}"
                ) from exc
            except httpx.RequestError as exc:
                if attempt < MAX_API_RETRIES:
                    wait = RETRY_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
                    logger.warning(
                        "Luma request error, retrying in %.1fs: %s", wait, exc
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Luma request error: {exc}") from exc

        raise RuntimeError("Luma generation creation failed after all retries")

    def _luma_poll_generation(self, gen_id: str) -> str:
        """Poll Luma until the generation completes. Returns the video URL."""
        deadline = time.monotonic() + GENERATION_POLL_TIMEOUT_SEC

        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.get(
                        f"{LUMA_API_BASE}/generations/{gen_id}",
                        headers={
                            "Authorization": f"Bearer {self._luma_key}",
                            "Accept": "application/json",
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
            except Exception as exc:
                logger.warning("Error polling Luma generation %s: %s", gen_id, exc)
                time.sleep(GENERATION_POLL_INTERVAL_SEC)
                continue

            state = data.get("state", "").lower()

            if state == "completed":
                assets = data.get("assets", {})
                video_url = assets.get("video")
                if not video_url:
                    raise RuntimeError(
                        f"Luma generation completed but no video URL: {data}"
                    )
                return video_url

            if state == "failed":
                failure = data.get("failure_reason", "unknown reason")
                raise RuntimeError(
                    f"Luma generation {gen_id} failed: {failure}"
                )

            logger.debug("Luma generation %s state: %s", gen_id, state)
            time.sleep(GENERATION_POLL_INTERVAL_SEC)

        raise TimeoutError(
            f"Luma generation {gen_id} did not complete within "
            f"{GENERATION_POLL_TIMEOUT_SEC}s"
        )

    @staticmethod
    def _luma_aspect_ratio(w: int, h: int) -> str:
        """Map pixel dimensions to Luma's aspect ratio string."""
        ratio = w / h
        if ratio > 1.5:
            return "16:9"
        if ratio < 0.75:
            return "9:16"
        if abs(ratio - 1.0) < 0.1:
            return "1:1"
        if ratio > 1.0:
            return "4:3"
        return "3:4"

    # ------------------------------------------------------------------
    # Ken Burns slideshow generation (for non-hero photos)
    # ------------------------------------------------------------------

    def _generate_slideshow_clips(
        self,
        regular_photos: list[tuple[Photo, str]],
        work_dir: str,
        out_w: int,
        out_h: int,
        job_id: str,
    ) -> dict[str, str]:
        """Produce a Ken Burns clip for each regular (non-hero) photo.

        Returns a mapping of ``photo_id -> local_clip_path``.
        """
        clips: dict[str, str] = {}
        if not regular_photos:
            return clips

        total = len(regular_photos)
        for idx, (photo, local_path) in enumerate(regular_photos):
            pid = str(photo.id)
            clip_path = os.path.join(work_dir, f"slide_{pid}.mp4")
            self._generate_ken_burns_clip(
                local_path, clip_path, DEFAULT_PHOTO_DURATION, out_w, out_h
            )
            clips[pid] = clip_path

            # Progress: slideshow occupies 50-70%
            pct = 50.0 + (20.0 * (idx + 1) / total)
            self._update_progress(job_id, pct)

        return clips

    @staticmethod
    def _generate_ken_burns_clip(
        image_path: str,
        output_path: str,
        duration: float,
        out_w: int,
        out_h: int,
    ) -> None:
        """Create a single Ken Burns (zoom + pan) clip from an image.

        Uses FFmpeg's zoompan filter which produces a slow zoom-in with
        slight panning, giving static images a cinematic feel.

        The zoompan filter parameters:
          - z: zoom factor that increases linearly from 1.0 to 1.15 over
            the clip duration (subtle 15 percent zoom).
          - x, y: pan towards centre as we zoom in.
          - d: total number of frames.
          - s: output resolution.
          - fps: output frame rate.
        """
        total_frames = int(duration * DEFAULT_OUTPUT_FPS)

        # zoompan expects its own internal fps; output fps is controlled
        # separately.  We render at 1/1 so each zoompan frame = 1 output frame.
        zoompan_filter = (
            f"zoompan="
            f"z='min(zoom+0.0005,1.15)':"
            f"x='iw/2-(iw/zoom/2)':"
            f"y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:"
            f"s={out_w}x{out_h}:"
            f"fps={DEFAULT_OUTPUT_FPS}"
        )

        cmd = [
            "ffmpeg", "-y",
            "-i", image_path,
            "-vf", zoompan_filter,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-t", str(duration),
            "-an",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg Ken Burns failed for {image_path}: {result.stderr[-500:]}"
            )

    # ------------------------------------------------------------------
    # Clip merging and stitching
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_clip_lists(
        photos: list[Photo],
        hero_clips: dict[str, str],
        slideshow_clips: dict[str, str],
    ) -> list[str]:
        """Return an ordered list of clip paths matching the original photo order."""
        ordered: list[str] = []
        for photo in photos:
            pid = str(photo.id)
            clip = hero_clips.get(pid) or slideshow_clips.get(pid)
            if clip and os.path.isfile(clip):
                ordered.append(clip)
        return ordered

    @staticmethod
    def _stitch_clips(
        clip_paths: list[str],
        output_path: str,
        out_w: int,
        out_h: int,
    ) -> None:
        """Concatenate clips with crossfade transitions using FFmpeg.

        For a small number of clips (typical for reels -- 10-25 clips) we
        build an FFmpeg filtergraph that applies ``xfade`` between each
        consecutive pair.  This produces smooth dissolve transitions without
        needing intermediate files.
        """
        if len(clip_paths) == 1:
            shutil.copy2(clip_paths[0], output_path)
            return

        transition_dur = DEFAULT_TRANSITION_DURATION

        # Build the ffmpeg command with xfade between consecutive clips.
        inputs: list[str] = []
        for path in clip_paths:
            inputs.extend(["-i", path])

        # Construct the xfade filter chain.
        # Each xfade takes two streams and produces one.  We chain them:
        #   [0][1]xfade -> [v01]; [v01][2]xfade -> [v012]; ...
        n = len(clip_paths)
        filter_parts: list[str] = []
        durations: list[float] = []

        # Probe each clip's duration.
        for path in clip_paths:
            dur = AIVideoPipeline._probe_duration(path)
            durations.append(dur if dur and dur > 0 else DEFAULT_PHOTO_DURATION)

        # Calculate offsets.  Each xfade starts transition_dur seconds
        # before the current clip ends.
        cumulative_offset = 0.0
        prev_label = "[0:v]"

        for i in range(1, n):
            # The transition starts at the point where the accumulated
            # duration minus the transition overlap has elapsed.
            offset = cumulative_offset + durations[i - 1] - transition_dur
            if offset < 0:
                offset = cumulative_offset + durations[i - 1] * 0.5

            out_label = f"[v{i}]" if i < n - 1 else "[vout]"
            filter_parts.append(
                f"{prev_label}[{i}:v]xfade=transition=fade:"
                f"duration={transition_dur}:offset={offset:.3f}{out_label}"
            )

            cumulative_offset = offset
            prev_label = out_label

        filter_complex = ";".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            # Fallback: simple concat without transitions.
            logger.warning(
                "xfade stitching failed, falling back to concat demuxer: %s",
                result.stderr[-500:],
            )
            AIVideoPipeline._stitch_clips_concat_fallback(
                clip_paths, output_path, out_w, out_h
            )

    @staticmethod
    def _stitch_clips_concat_fallback(
        clip_paths: list[str],
        output_path: str,
        out_w: int,
        out_h: int,
    ) -> None:
        """Fallback stitching via FFmpeg concat demuxer (no transitions)."""
        work_dir = os.path.dirname(output_path)
        list_file = os.path.join(work_dir, "concat_list.txt")

        with open(list_file, "w") as fp:
            for path in clip_paths:
                # FFmpeg concat requires single-quoted paths with escaping.
                escaped = path.replace("'", "'\\''")
                fp.write(f"file '{escaped}'\n")

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-vf", f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                   f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black",
            "-movflags", "+faststart",
            "-an",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg concat fallback failed: {result.stderr[-500:]}"
            )

    # ------------------------------------------------------------------
    # Music overlay
    # ------------------------------------------------------------------

    def _download_music(self, music_track: str, work_dir: str) -> str:
        """Download the music track from S3 to local disk."""
        ext = Path(music_track).suffix or ".mp3"
        local_path = os.path.join(work_dir, f"music{ext}")

        try:
            raw = self.storage.download_file(music_track)
            with open(local_path, "wb") as fp:
                fp.write(raw)
            return local_path
        except Exception as exc:
            logger.warning("Could not download music track '%s': %s", music_track, exc)
            raise

    @staticmethod
    def _add_music(
        video_path: str,
        music_path: str,
        output_path: str,
    ) -> None:
        """Merge music with the video, fading out at the end.

        The music is trimmed/looped to match the video duration and a
        3-second fade-out is applied at the end.
        """
        video_duration = AIVideoPipeline._probe_duration(video_path) or 30.0
        fade_start = max(0, video_duration - 3.0)

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", music_path,
            "-filter_complex",
            (
                f"[1:a]aloop=loop=-1:size=2e+09,atrim=0:{video_duration:.3f},"
                f"afade=t=out:st={fade_start:.3f}:d=3[aout]"
            ),
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg music overlay failed: {result.stderr[-500:]}"
            )

    # ------------------------------------------------------------------
    # Text overlays
    # ------------------------------------------------------------------

    @staticmethod
    def _add_text_overlays(
        video_path: str,
        output_path: str,
        intro_text: Optional[str],
        show_dates: bool,
        show_locations: bool,
        photos: list[Photo],
        out_w: int,
        out_h: int,
    ) -> None:
        """Burn text overlays into the video using FFmpeg drawtext.

        Currently supports:
        - Intro text displayed in the first 3 seconds with fade-in/out.
        - Date/location stamps are prepared as drawtext filters
          (placeholder -- full per-photo timing would require segment
          offset tracking which is wired up but simplified here).
        """
        filters: list[str] = []

        # Sanitize text for FFmpeg drawtext (escape special chars).
        def _esc(text: str) -> str:
            return (
                text.replace("\\", "\\\\")
                .replace(":", "\\:")
                .replace("'", "\\'")
                .replace("%", "%%")
            )

        if intro_text:
            safe_text = _esc(intro_text)
            filters.append(
                f"drawtext="
                f"text='{safe_text}':"
                f"fontsize={out_w // 20}:"
                f"fontcolor=white:"
                f"borderw=2:"
                f"bordercolor=black@0.6:"
                f"x=(w-text_w)/2:"
                f"y=(h-text_h)/2:"
                f"enable='between(t,0.5,3.5)':"
                f"alpha='if(lt(t,1),t-0.5,if(gt(t,3),3.5-t,1))'"
            )

        if show_dates and photos:
            first_photo = photos[0]
            if first_photo.taken_at:
                date_str = _esc(first_photo.taken_at.strftime("%B %d, %Y"))
                # Display date stamp in the lower-left for the first few seconds.
                start_t = 3.5 if intro_text else 0.5
                filters.append(
                    f"drawtext="
                    f"text='{date_str}':"
                    f"fontsize={out_w // 30}:"
                    f"fontcolor=white:"
                    f"borderw=1:"
                    f"bordercolor=black@0.5:"
                    f"x={out_w // 20}:"
                    f"y=h-{out_h // 10}:"
                    f"enable='between(t,{start_t},{start_t + 3})'"
                )

        if show_locations and photos:
            first_photo = photos[0]
            trip = first_photo.trip
            if trip and trip.location_label:
                loc_str = _esc(trip.location_label)
                start_t = 3.5 if intro_text else 0.5
                filters.append(
                    f"drawtext="
                    f"text='{loc_str}':"
                    f"fontsize={out_w // 35}:"
                    f"fontcolor=white@0.9:"
                    f"borderw=1:"
                    f"bordercolor=black@0.5:"
                    f"x={out_w // 20}:"
                    f"y=h-{out_h // 15}:"
                    f"enable='between(t,{start_t},{start_t + 3})'"
                )

        if not filters:
            # Nothing to overlay -- just copy.
            shutil.copy2(video_path, output_path)
            return

        filter_str = ",".join(filters)

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vf", filter_str,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            logger.warning(
                "FFmpeg text overlay failed, copying without overlays: %s",
                result.stderr[-500:],
            )
            shutil.copy2(video_path, output_path)

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _download_video(url: str, output_path: str) -> None:
        """Download a video file from a URL to local disk."""
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(output_path, "wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                        fp.write(chunk)

    @staticmethod
    def _reencode_clip(clip_path: str, out_w: int, out_h: int) -> None:
        """Re-encode a clip in-place to target dimensions and constant fps."""
        tmp_path = clip_path + ".tmp.mp4"

        cmd = [
            "ffmpeg", "-y",
            "-i", clip_path,
            "-vf", (
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black"
            ),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-r", str(DEFAULT_OUTPUT_FPS),
            "-pix_fmt", "yuv420p",
            "-an",
            tmp_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            # If re-encoding fails, keep the original.
            logger.warning(
                "Re-encoding failed, keeping original clip: %s",
                result.stderr[-500:],
            )
            if os.path.isfile(tmp_path):
                os.unlink(tmp_path)
            return

        # Replace original with re-encoded version.
        os.replace(tmp_path, clip_path)

    @staticmethod
    def _probe_duration(file_path: str) -> Optional[float]:
        """Use ffprobe to get the duration of a media file in seconds."""
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            file_path,
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                return float(data.get("format", {}).get("duration", 0))
        except Exception:
            pass
        return None

    @staticmethod
    def _update_progress(job_id: str, progress: float) -> None:
        """Persist job progress to the database."""
        try:
            with SyncSession() as session:
                job = session.query(Job).filter(
                    Job.id == uuid.UUID(job_id)
                ).first()
                if job:
                    job.progress = min(progress, 100.0)
                    session.commit()
        except Exception as exc:
            logger.warning("Failed to update job progress: %s", exc)
