"""
Smart Slideshow Reel Generation Pipeline for ReelCraft.

Generates polished Instagram-style reels from curated photos using FFmpeg:
- Ken Burns effect (zoom/pan) on each photo
- Smooth xfade transitions between clips
- Text overlays (intro title, optional date stamps)
- Music track with auto-trim, fade-out, and beat-synced transitions
- Output: 1080x1920, 9:16, H.264+AAC, 15-60 seconds
"""

import json
import logging
import math
import os
import random
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.models.models import Job, JobStatus, Photo, Reel
from app.services.storage import StorageService

logger = logging.getLogger(__name__)

settings = get_settings()

# Sync engine for Celery workers
_sync_engine = create_engine(settings.DATABASE_URL_SYNC)
SyncSessionFactory = sessionmaker(bind=_sync_engine)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_WIDTH = settings.DEFAULT_OUTPUT_WIDTH      # 1080
OUTPUT_HEIGHT = settings.DEFAULT_OUTPUT_HEIGHT    # 1920
PHOTO_DURATION = settings.DEFAULT_PHOTO_DURATION  # 3.0 seconds
TRANSITION_DURATION = settings.DEFAULT_TRANSITION_DURATION  # 0.4 seconds

MIN_REEL_DURATION = 15.0
MAX_REEL_DURATION = 60.0

TRANSITION_TYPES = ["fade", "wipeleft", "slideup", "circleopen"]

KEN_BURNS_EFFECTS = ["zoom_in", "zoom_out", "pan_left", "pan_right"]

# Ken Burns zoom range (1.0 = no zoom, 1.15 = 15% zoom)
KB_ZOOM_START_MIN = 1.0
KB_ZOOM_START_MAX = 1.05
KB_ZOOM_END_MIN = 1.10
KB_ZOOM_END_MAX = 1.20

# Frame rate for generated clips
FPS = 30

# Font settings for text overlays
FONT_SIZE_TITLE = 56
FONT_SIZE_DATE = 36
FONT_COLOR = "white"
FONT_BORDER_COLOR = "black"
FONT_BORDER_WIDTH = 3


class SlideshowPipeline:
    """Generates a polished slideshow reel from curated photos using FFmpeg."""

    def __init__(self):
        self.storage = StorageService()
        self.settings = settings

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, project_id: str, job_id: str, reel_id: str) -> None:
        """
        Main pipeline entry point, called from the Celery worker.

        Args:
            project_id: UUID of the project (as string).
            job_id: UUID of the job for progress tracking (as string).
            reel_id: UUID of the Reel record (as string).
        """
        workdir = tempfile.mkdtemp(prefix="reelcraft_slideshow_")
        logger.info(
            "Starting slideshow pipeline: project=%s job=%s reel=%s workdir=%s",
            project_id, job_id, reel_id, workdir,
        )

        try:
            self._update_progress(job_id, 5.0)

            # --- Step 1: Load reel config and fetch photos ----------------
            reel_config = self._load_reel_config(reel_id)
            photos = self._fetch_photos(project_id, reel_config)

            if not photos:
                raise ValueError("No selected photos found for this project")

            self._update_progress(job_id, 10.0)
            logger.info("Loaded %d photos for reel", len(photos))

            # --- Step 2: Download photos from S3 -------------------------
            photo_paths = self._download_photos(photos, workdir)
            self._update_progress(job_id, 20.0)

            # --- Step 3: Determine per-photo durations --------------------
            # If music is provided, attempt beat detection for transition timing
            music_path = None
            beat_times = None
            if reel_config.get("music_track"):
                music_path = self._download_music(reel_config["music_track"], workdir)
                beat_times = self._detect_beats(music_path)

            photo_durations = self._compute_photo_durations(
                num_photos=len(photos),
                beat_times=beat_times,
            )
            self._update_progress(job_id, 25.0)

            # --- Step 4: Create Ken Burns clips ---------------------------
            clip_paths = self._create_ken_burns_clips(
                photo_paths, photo_durations, workdir, job_id,
            )
            self._update_progress(job_id, 55.0)

            # --- Step 5: Stitch clips with xfade transitions --------------
            stitched_path = self._stitch_clips_with_transitions(
                clip_paths, workdir,
            )
            self._update_progress(job_id, 70.0)

            # --- Step 6: Add text overlays --------------------------------
            overlaid_path = self._add_text_overlays(
                stitched_path, reel_config, photos, photo_durations, workdir,
            )
            self._update_progress(job_id, 80.0)

            # --- Step 7: Add music track ----------------------------------
            if music_path:
                video_duration = self._get_media_duration(overlaid_path)
                final_video_path = self._add_music(
                    overlaid_path, music_path, video_duration, workdir,
                )
            else:
                # No music: add a silent audio stream for compatibility
                final_video_path = self._add_silent_audio(overlaid_path, workdir)

            self._update_progress(job_id, 90.0)

            # --- Step 8: Upload to S3 and update DB -----------------------
            final_duration = self._get_media_duration(final_video_path)
            s3_key = self._upload_reel(final_video_path, project_id, reel_id)
            self._finalize_reel(reel_id, s3_key, final_duration)
            self._update_progress(job_id, 100.0)

            logger.info(
                "Slideshow pipeline completed: reel=%s duration=%.1fs s3_key=%s",
                reel_id, final_duration, s3_key,
            )

        except Exception:
            logger.exception("Slideshow pipeline failed: reel=%s", reel_id)
            self._mark_reel_failed(reel_id)
            raise

        finally:
            # Clean up temporary working directory
            shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Step 1: Load reel config and fetch photos
    # ------------------------------------------------------------------

    def _load_reel_config(self, reel_id: str) -> dict:
        """Load the Reel record and return its configuration as a dict."""
        with SyncSessionFactory() as session:
            reel = session.query(Reel).filter(
                Reel.id == uuid.UUID(reel_id)
            ).first()
            if not reel:
                raise ValueError(f"Reel not found: {reel_id}")

            reel.status = "processing"
            session.commit()

            return {
                "intro_text": reel.intro_text,
                "show_date_stamps": reel.show_date_stamps,
                "show_location_labels": reel.show_location_labels,
                "music_track": reel.music_track,
                "music_mood": reel.music_mood,
                "photo_order": reel.photo_order,  # list of photo ID strings or None
            }

    def _fetch_photos(self, project_id: str, reel_config: dict) -> list[dict]:
        """
        Fetch selected photos from the database.

        Returns a list of dicts with photo metadata, ordered according to
        the reel's photo_order (if specified) or chronologically by taken_at.
        """
        with SyncSessionFactory() as session:
            query = session.query(Photo).filter(
                Photo.project_id == uuid.UUID(project_id),
                Photo.is_selected.is_(True),
            )

            photos_all = query.all()

            # Build a lookup by ID
            photo_map = {str(p.id): p for p in photos_all}

            # Determine ordering
            ordered_photo_ids = reel_config.get("photo_order")
            if ordered_photo_ids:
                # Use the explicit order, filtering to only selected photos
                ordered = []
                for pid in ordered_photo_ids:
                    if pid in photo_map:
                        ordered.append(photo_map[pid])
                # Append any selected photos not in the explicit list
                explicit_set = set(ordered_photo_ids)
                for p in photos_all:
                    if str(p.id) not in explicit_set:
                        ordered.append(p)
                photos_all = ordered
            else:
                # Default: chronological by taken_at, with nulls last
                photos_all = sorted(
                    photos_all,
                    key=lambda p: (p.taken_at is None, p.taken_at or p.created_at),
                )

            return [
                {
                    "id": str(p.id),
                    "s3_key": p.s3_key,
                    "filename": p.filename,
                    "taken_at": p.taken_at.isoformat() if p.taken_at else None,
                    "aesthetic_score": p.aesthetic_score,
                    "scene_type": p.scene_type,
                    "is_hero_shot": p.is_hero_shot,
                    "latitude": p.latitude,
                    "longitude": p.longitude,
                    "width": p.width,
                    "height": p.height,
                }
                for p in photos_all
            ]

    # ------------------------------------------------------------------
    # Step 2: Download photos from S3
    # ------------------------------------------------------------------

    def _download_photos(self, photos: list[dict], workdir: str) -> list[str]:
        """Download all photos from S3 into the working directory."""
        photo_dir = os.path.join(workdir, "photos")
        os.makedirs(photo_dir, exist_ok=True)

        paths = []
        for i, photo in enumerate(photos):
            ext = photo["filename"].rsplit(".", 1)[-1] if "." in photo["filename"] else "jpg"
            local_path = os.path.join(photo_dir, f"{i:04d}_{photo['id']}.{ext}")
            file_bytes = self.storage.download_file(photo["s3_key"])
            with open(local_path, "wb") as f:
                f.write(file_bytes)
            paths.append(local_path)
            logger.debug("Downloaded photo %d/%d: %s", i + 1, len(photos), local_path)

        return paths

    # ------------------------------------------------------------------
    # Music download and beat detection
    # ------------------------------------------------------------------

    def _download_music(self, music_track: str, workdir: str) -> str:
        """
        Download the music track from S3.

        music_track can be an S3 key or a predefined track name.
        """
        music_dir = os.path.join(workdir, "music")
        os.makedirs(music_dir, exist_ok=True)

        ext = music_track.rsplit(".", 1)[-1] if "." in music_track else "mp3"
        local_path = os.path.join(music_dir, f"track.{ext}")

        file_bytes = self.storage.download_file(music_track)
        with open(local_path, "wb") as f:
            f.write(file_bytes)

        logger.info("Downloaded music track: %s -> %s", music_track, local_path)
        return local_path

    def _detect_beats(self, music_path: str) -> Optional[list[float]]:
        """
        Use librosa for beat detection on the music track.

        Returns a list of beat timestamps (in seconds), or None if
        librosa is not available or detection fails.
        """
        try:
            import librosa
            import numpy as np

            y, sr = librosa.load(music_path, sr=22050, mono=True)
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

            if beat_times:
                logger.info(
                    "Beat detection: tempo=%.1f BPM, %d beats detected",
                    float(tempo) if not isinstance(tempo, float) else tempo,
                    len(beat_times),
                )
                return beat_times

        except ImportError:
            logger.warning("librosa not installed; skipping beat detection")
        except Exception:
            logger.warning("Beat detection failed; using default timing", exc_info=True)

        return None

    # ------------------------------------------------------------------
    # Step 3: Compute per-photo durations
    # ------------------------------------------------------------------

    def _compute_photo_durations(
        self,
        num_photos: int,
        beat_times: Optional[list[float]] = None,
    ) -> list[float]:
        """
        Compute the display duration for each photo.

        If beat_times is provided, align photo transitions to musical beats.
        Otherwise, use the default PHOTO_DURATION (constrained to 2-4 seconds).

        The total reel duration is clamped to [MIN_REEL_DURATION, MAX_REEL_DURATION].
        """
        if beat_times and len(beat_times) >= num_photos + 1:
            # Pick beat_times that are roughly evenly spaced for our number of photos
            # We need num_photos intervals, so num_photos+1 beat boundaries
            total_beats = len(beat_times)
            step = max(1, total_beats // (num_photos + 1))

            durations = []
            for i in range(num_photos):
                start_idx = i * step
                end_idx = min((i + 1) * step, total_beats - 1)
                dur = beat_times[end_idx] - beat_times[start_idx]
                # Clamp each photo to 2-4 seconds
                dur = max(2.0, min(4.0, dur))
                durations.append(dur)

            # Adjust total to fit within limits
            durations = self._clamp_total_duration(durations, num_photos)
            return durations

        # Default: uniform duration
        base_duration = PHOTO_DURATION  # 3.0s
        # Account for transitions in total duration estimate
        num_transitions = max(0, num_photos - 1)
        effective_total = (base_duration * num_photos) - (TRANSITION_DURATION * num_transitions)

        if effective_total > MAX_REEL_DURATION:
            # Reduce per-photo duration
            base_duration = (MAX_REEL_DURATION + TRANSITION_DURATION * num_transitions) / num_photos
            base_duration = max(2.0, base_duration)
        elif effective_total < MIN_REEL_DURATION and num_photos > 0:
            # Increase per-photo duration
            base_duration = (MIN_REEL_DURATION + TRANSITION_DURATION * num_transitions) / num_photos
            base_duration = min(4.0, base_duration)

        return [round(base_duration, 2)] * num_photos

    def _clamp_total_duration(
        self, durations: list[float], num_photos: int
    ) -> list[float]:
        """Scale durations so the total effective reel length is within bounds."""
        num_transitions = max(0, num_photos - 1)
        total = sum(durations) - (TRANSITION_DURATION * num_transitions)

        if total < MIN_REEL_DURATION:
            scale = (MIN_REEL_DURATION + TRANSITION_DURATION * num_transitions) / sum(durations)
            durations = [max(2.0, min(4.0, d * scale)) for d in durations]
        elif total > MAX_REEL_DURATION:
            scale = (MAX_REEL_DURATION + TRANSITION_DURATION * num_transitions) / sum(durations)
            durations = [max(2.0, min(4.0, d * scale)) for d in durations]

        return [round(d, 2) for d in durations]

    # ------------------------------------------------------------------
    # Step 4: Create Ken Burns clips
    # ------------------------------------------------------------------

    def _create_ken_burns_clips(
        self,
        photo_paths: list[str],
        durations: list[float],
        workdir: str,
        job_id: str,
    ) -> list[str]:
        """
        Create a Ken Burns (zoom/pan) video clip for each photo using FFmpeg.

        Each clip is OUTPUT_WIDTH x OUTPUT_HEIGHT at FPS frames per second.
        """
        clips_dir = os.path.join(workdir, "clips")
        os.makedirs(clips_dir, exist_ok=True)

        clip_paths = []
        total = len(photo_paths)

        for i, (photo_path, duration) in enumerate(zip(photo_paths, durations)):
            clip_path = os.path.join(clips_dir, f"clip_{i:04d}.mp4")
            effect = random.choice(KEN_BURNS_EFFECTS)

            self._render_ken_burns_clip(
                photo_path=photo_path,
                output_path=clip_path,
                duration=duration,
                effect=effect,
            )
            clip_paths.append(clip_path)

            # Update progress: clips phase runs from 25% to 55%
            progress = 25.0 + (30.0 * (i + 1) / total)
            self._update_progress(job_id, progress)
            logger.debug("Created clip %d/%d: %s (%.1fs, %s)", i + 1, total, clip_path, duration, effect)

        return clip_paths

    def _render_ken_burns_clip(
        self,
        photo_path: str,
        output_path: str,
        duration: float,
        effect: str,
    ) -> None:
        """
        Render a single Ken Burns clip using FFmpeg's zoompan filter.

        The zoompan filter parameters:
        - z: zoom level expression (animated over time)
        - x, y: pan position expressions
        - d: total number of frames
        - s: output size
        - fps: frames per second
        """
        total_frames = int(duration * FPS)

        # Zoom parameters
        z_start = round(random.uniform(KB_ZOOM_START_MIN, KB_ZOOM_START_MAX), 4)
        z_end = round(random.uniform(KB_ZOOM_END_MIN, KB_ZOOM_END_MAX), 4)

        if effect == "zoom_in":
            # Zoom in: start wide, end tight, centered
            zoom_expr = f"'{z_start}+({z_end}-{z_start})*on/{total_frames}'"
            x_expr = f"'iw/2-(iw/zoom/2)'"
            y_expr = f"'ih/2-(ih/zoom/2)'"

        elif effect == "zoom_out":
            # Zoom out: start tight, end wide, centered
            zoom_expr = f"'{z_end}-({z_end}-{z_start})*on/{total_frames}'"
            x_expr = f"'iw/2-(iw/zoom/2)'"
            y_expr = f"'ih/2-(ih/zoom/2)'"

        elif effect == "pan_left":
            # Pan from right to left with slight zoom
            mid_zoom = round((z_start + z_end) / 2, 4)
            zoom_expr = f"'{mid_zoom}'"
            # x pans from right side to left side
            x_expr = f"'(iw-iw/zoom)*(1-on/{total_frames})'"
            y_expr = f"'ih/2-(ih/zoom/2)'"

        elif effect == "pan_right":
            # Pan from left to right with slight zoom
            mid_zoom = round((z_start + z_end) / 2, 4)
            zoom_expr = f"'{mid_zoom}'"
            # x pans from left side to right side
            x_expr = f"'(iw-iw/zoom)*(on/{total_frames})'"
            y_expr = f"'ih/2-(ih/zoom/2)'"

        else:
            # Fallback: gentle zoom in centered
            zoom_expr = f"'{z_start}+({z_end}-{z_start})*on/{total_frames}'"
            x_expr = f"'iw/2-(iw/zoom/2)'"
            y_expr = f"'ih/2-(ih/zoom/2)'"

        # Build the FFmpeg command
        # 1. Scale the input image to fill the output frame (cover mode)
        # 2. Apply zoompan for the Ken Burns effect
        # 3. Ensure exact output dimensions with a final scale + pad
        zoompan_filter = (
            f"zoompan="
            f"z={zoom_expr}:"
            f"x={x_expr}:"
            f"y={y_expr}:"
            f"d={total_frames}:"
            f"s={OUTPUT_WIDTH}x{OUTPUT_HEIGHT}:"
            f"fps={FPS}"
        )

        # First scale the input so the short edge covers the output dimensions
        # Then apply zoompan, which outputs at OUTPUT_WIDTH x OUTPUT_HEIGHT
        filter_complex = (
            f"scale={OUTPUT_WIDTH * 2}:{OUTPUT_HEIGHT * 2}:force_original_aspect_ratio=increase,"
            f"crop={OUTPUT_WIDTH * 2}:{OUTPUT_HEIGHT * 2},"
            f"{zoompan_filter},"
            f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:flags=lanczos,"
            f"setsar=1"
        )

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", photo_path,
            "-vf", filter_complex,
            "-t", str(duration),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-an",  # no audio at this stage
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            logger.error("FFmpeg Ken Burns failed: %s", result.stderr[-2000:])
            raise RuntimeError(
                f"FFmpeg Ken Burns clip creation failed for {photo_path}: "
                f"{result.stderr[-500:]}"
            )

    # ------------------------------------------------------------------
    # Step 5: Stitch clips with xfade transitions
    # ------------------------------------------------------------------

    def _stitch_clips_with_transitions(
        self,
        clip_paths: list[str],
        workdir: str,
    ) -> str:
        """
        Stitch all clips together using FFmpeg's xfade filter for smooth transitions.

        For N clips, we apply N-1 xfade filters in a chain.
        """
        if len(clip_paths) == 1:
            return clip_paths[0]

        output_path = os.path.join(workdir, "stitched.mp4")

        # Build a complex filter graph with chained xfade filters
        inputs = []
        for path in clip_paths:
            inputs.extend(["-i", path])

        filter_parts = []
        # Track the running offset for each transition
        # Each clip's duration minus transition overlap
        clip_durations = [self._get_media_duration(p) for p in clip_paths]

        # Build the xfade chain
        # First pair: [0:v] xfade [1:v] -> [v01]
        # Then: [v01] xfade [2:v] -> [v012], etc.
        cumulative_offset = 0.0
        prev_label = "[0:v]"

        for i in range(1, len(clip_paths)):
            transition = random.choice(TRANSITION_TYPES)
            # Offset is the time in the *output* stream where the transition starts
            cumulative_offset += clip_durations[i - 1] - TRANSITION_DURATION
            # For chained xfade, the offset must be relative to the accumulated output
            if i == 1:
                offset = clip_durations[0] - TRANSITION_DURATION
            else:
                # After the first xfade, the output duration is
                # sum(durations[0..i-1]) - (i-1)*transition_duration
                offset = sum(clip_durations[:i]) - (i * TRANSITION_DURATION)

            # Ensure offset is not negative
            offset = max(0.0, offset)

            out_label = f"[v{i}]" if i < len(clip_paths) - 1 else "[vout]"

            filter_parts.append(
                f"{prev_label}[{i}:v]xfade=transition={transition}:"
                f"duration={TRANSITION_DURATION}:offset={offset:.4f}{out_label}"
            )
            prev_label = out_label

        filter_complex = ";".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-an",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )

        if result.returncode != 0:
            logger.error("FFmpeg xfade stitching failed: %s", result.stderr[-2000:])
            raise RuntimeError(
                f"FFmpeg clip stitching failed: {result.stderr[-500:]}"
            )

        logger.info("Stitched %d clips into %s", len(clip_paths), output_path)
        return output_path

    # ------------------------------------------------------------------
    # Step 6: Text overlays
    # ------------------------------------------------------------------

    def _add_text_overlays(
        self,
        video_path: str,
        reel_config: dict,
        photos: list[dict],
        photo_durations: list[float],
        workdir: str,
    ) -> str:
        """
        Add text overlays to the video:
        - Intro text (trip name / location) during the first 2-3 seconds
        - Optional date stamps on each photo
        """
        intro_text = reel_config.get("intro_text")
        show_dates = reel_config.get("show_date_stamps", False)

        if not intro_text and not show_dates:
            return video_path

        output_path = os.path.join(workdir, "overlaid.mp4")
        drawtext_filters = []

        # --- Intro text overlay ---
        if intro_text:
            # Sanitize text for FFmpeg drawtext (escape special chars)
            safe_text = self._escape_ffmpeg_text(intro_text)
            # Display during the first 2.5 seconds with fade in/out
            drawtext_filters.append(
                f"drawtext="
                f"text='{safe_text}':"
                f"fontsize={FONT_SIZE_TITLE}:"
                f"fontcolor={FONT_COLOR}:"
                f"borderw={FONT_BORDER_WIDTH}:"
                f"bordercolor={FONT_BORDER_COLOR}:"
                f"x=(w-text_w)/2:"
                f"y=h*0.78:"
                f"enable='between(t,0.3,2.8)':"
                f"alpha='if(lt(t,0.6),((t-0.3)/0.3),if(gt(t,2.3),(2.8-t)/0.5,1))'"
            )

        # --- Date stamp overlays ---
        if show_dates:
            cumulative_time = 0.0
            for i, photo in enumerate(photos):
                if photo.get("taken_at"):
                    # Parse the ISO date and format it nicely
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(photo["taken_at"])
                        date_str = dt.strftime("%b %d, %Y")
                    except (ValueError, TypeError):
                        date_str = None

                    if date_str:
                        safe_date = self._escape_ffmpeg_text(date_str)
                        start_t = cumulative_time + 0.2
                        end_t = cumulative_time + photo_durations[i] - 0.2

                        if end_t > start_t:
                            drawtext_filters.append(
                                f"drawtext="
                                f"text='{safe_date}':"
                                f"fontsize={FONT_SIZE_DATE}:"
                                f"fontcolor={FONT_COLOR}:"
                                f"borderw=2:"
                                f"bordercolor={FONT_BORDER_COLOR}:"
                                f"x=w*0.05:"
                                f"y=h*0.92:"
                                f"enable='between(t,{start_t:.2f},{end_t:.2f})':"
                                f"alpha='if(lt(t,{start_t + 0.3:.2f}),((t-{start_t:.2f})/0.3),"
                                f"if(gt(t,{end_t - 0.3:.2f}),({end_t:.2f}-t)/0.3,1))'"
                            )

                # Move to next photo's start (accounting for transition overlap)
                if i < len(photo_durations):
                    cumulative_time += photo_durations[i]
                    if i < len(photo_durations) - 1:
                        cumulative_time -= TRANSITION_DURATION

        if not drawtext_filters:
            return video_path

        filter_str = ",".join(drawtext_filters)

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vf", filter_str,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-an",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
        )

        if result.returncode != 0:
            logger.warning(
                "Text overlay failed, returning video without overlays: %s",
                result.stderr[-1000:],
            )
            return video_path

        logger.info("Added text overlays to video")
        return output_path

    @staticmethod
    def _escape_ffmpeg_text(text: str) -> str:
        """Escape special characters for FFmpeg drawtext filter."""
        # FFmpeg drawtext requires escaping of: \ ' : %
        text = text.replace("\\", "\\\\")
        text = text.replace("'", "\\'")
        text = text.replace(":", "\\:")
        text = text.replace("%", "%%")
        return text

    # ------------------------------------------------------------------
    # Step 7: Music
    # ------------------------------------------------------------------

    def _add_music(
        self,
        video_path: str,
        music_path: str,
        video_duration: float,
        workdir: str,
    ) -> str:
        """
        Add the music track to the video, auto-trimming and fading out
        to match the video length.
        """
        output_path = os.path.join(workdir, "final_with_music.mp4")

        # Fade out over the last 2 seconds (or less if video is very short)
        fade_duration = min(2.0, video_duration * 0.15)
        fade_start = video_duration - fade_duration

        # Audio filter: trim to video length, apply fade out
        audio_filter = (
            f"atrim=0:{video_duration:.4f},"
            f"afade=t=in:st=0:d=0.5,"
            f"afade=t=out:st={fade_start:.4f}:d={fade_duration:.4f},"
            f"asetpts=PTS-STARTPTS"
        )

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", music_path,
            "-filter_complex", f"[1:a]{audio_filter}[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",  # no re-encode of video
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            logger.warning(
                "Music addition failed, returning video without music: %s",
                result.stderr[-1000:],
            )
            return video_path

        logger.info(
            "Added music track (%.1fs, fade-out at %.1fs)",
            video_duration, fade_start,
        )
        return output_path

    def _add_silent_audio(self, video_path: str, workdir: str) -> str:
        """
        Add a silent audio stream to ensure the output MP4 has both
        video and audio tracks for maximum player compatibility.
        """
        output_path = os.path.join(workdir, "final_silent.mp4")

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-f", "lavfi",
            "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode != 0:
            logger.warning(
                "Silent audio addition failed, returning video as-is: %s",
                result.stderr[-500:],
            )
            return video_path

        return output_path

    # ------------------------------------------------------------------
    # Step 8: Upload and finalize
    # ------------------------------------------------------------------

    def _upload_reel(self, video_path: str, project_id: str, reel_id: str) -> str:
        """Upload the final MP4 to S3 and return the S3 key."""
        with open(video_path, "rb") as f:
            file_bytes = f.read()

        s3_key = self.storage.upload_reel(file_bytes, project_id, reel_id)
        logger.info("Uploaded reel to S3: %s (%.1f MB)", s3_key, len(file_bytes) / 1_000_000)
        return s3_key

    def _finalize_reel(self, reel_id: str, s3_key: str, duration: float) -> None:
        """Update the Reel record with the final S3 key, duration, and status."""
        with SyncSessionFactory() as session:
            reel = session.query(Reel).filter(
                Reel.id == uuid.UUID(reel_id)
            ).first()
            if reel:
                reel.s3_key = s3_key
                reel.duration = round(duration, 2)
                reel.status = "completed"
                session.commit()
                logger.info("Reel finalized: id=%s duration=%.1fs", reel_id, duration)

    def _mark_reel_failed(self, reel_id: str) -> None:
        """Mark the reel as failed in the database."""
        try:
            with SyncSessionFactory() as session:
                reel = session.query(Reel).filter(
                    Reel.id == uuid.UUID(reel_id)
                ).first()
                if reel:
                    reel.status = "failed"
                    session.commit()
        except Exception:
            logger.exception("Failed to mark reel as failed: %s", reel_id)

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _update_progress(self, job_id: str, progress: float) -> None:
        """Update the job's progress percentage in the database."""
        try:
            with SyncSessionFactory() as session:
                job = session.query(Job).filter(
                    Job.id == uuid.UUID(job_id)
                ).first()
                if job:
                    job.progress = min(progress, 100.0)
                    if progress >= 100.0:
                        job.status = JobStatus.COMPLETED
                    elif job.status == JobStatus.PENDING:
                        job.status = JobStatus.PROCESSING
                    session.commit()
        except Exception:
            logger.warning("Failed to update job progress: %s", job_id, exc_info=True)

    @staticmethod
    def _get_media_duration(file_path: str) -> float:
        """Get the duration of a media file using ffprobe."""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            file_path,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"ffprobe failed for {file_path}: {result.stderr[-500:]}"
            )

        data = json.loads(result.stdout)
        duration_str = data.get("format", {}).get("duration")
        if duration_str is None:
            raise RuntimeError(f"Could not determine duration of {file_path}")

        return float(duration_str)
