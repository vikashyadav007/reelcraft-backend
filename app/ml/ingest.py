"""
Photo Ingestion & Metadata Pipeline for ReelCraft.

Handles three stages:
  1. EXIF extraction  - camera metadata, GPS, timestamps
  2. Trip/Event detection - temporal-spatial clustering with DBSCAN
  3. Face detection & grouping - 128-d encodings clustered per person

Designed to run synchronously inside Celery workers.
"""

from __future__ import annotations

import io
import logging
import uuid
from datetime import datetime
from math import atan2, cos, radians, sin, sqrt
from typing import Any, Optional

import exifread
import numpy as np

try:
    import face_recognition
    HAS_FACE_RECOGNITION = True
except ImportError:
    HAS_FACE_RECOGNITION = False
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from PIL import Image
from sklearn.cluster import DBSCAN
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.models.models import Job, JobStatus, Photo, Trip
from app.services.storage import StorageService

logger = logging.getLogger(__name__)

settings = get_settings()

# ---------------------------------------------------------------------------
# Sync SQLAlchemy engine for Celery workers
# ---------------------------------------------------------------------------
_sync_engine = create_engine(
    settings.DATABASE_URL_SYNC,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)
SyncSession = sessionmaker(bind=_sync_engine)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EVENT_TIME_GAP_HOURS = 4       # photos >4 h apart → new event
EVENT_DISTANCE_KM = 50         # photos >50 km apart → new event
EARTH_RADIUS_KM = 6371.0
FACE_ENCODING_TOLERANCE = 0.55  # DBSCAN eps for face grouping (lower = stricter)
GEOCODE_USER_AGENT = "reelcraft-ingest/1.0"
GEOCODE_TIMEOUT = 10


# ═══════════════════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════════════════

def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two GPS points."""
    rlat1, rlon1, rlat2, rlon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = rlat2 - rlat1
    dlon = rlon2 - rlon1
    a = sin(dlat / 2) ** 2 + cos(rlat1) * cos(rlat2) * sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * atan2(sqrt(a), sqrt(1 - a))


def _dms_to_decimal(dms_values, ref: str) -> Optional[float]:
    """Convert EXIF GPS DMS (degrees-minutes-seconds) to decimal degrees."""
    try:
        degrees = float(dms_values.values[0].num) / float(dms_values.values[0].den)
        minutes = float(dms_values.values[1].num) / float(dms_values.values[1].den)
        seconds = float(dms_values.values[2].num) / float(dms_values.values[2].den)
        decimal = degrees + minutes / 60.0 + seconds / 3600.0
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except (AttributeError, IndexError, ZeroDivisionError, TypeError):
        return None


def _parse_exif_datetime(value: str) -> Optional[datetime]:
    """Parse common EXIF datetime formats."""
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(value).strip(), fmt)
        except (ValueError, TypeError):
            continue
    return None


def _safe_float(tag_value) -> Optional[float]:
    """Extract a float from an EXIF tag, handling Ratio objects."""
    try:
        val = tag_value.values[0]
        if hasattr(val, "num") and hasattr(val, "den"):
            if val.den == 0:
                return None
            return float(val.num) / float(val.den)
        return float(val)
    except (AttributeError, IndexError, TypeError, ZeroDivisionError, ValueError):
        return None


def _safe_int(tag_value) -> Optional[int]:
    """Extract an int from an EXIF tag."""
    try:
        val = tag_value.values[0]
        return int(val)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _reverse_geocode(lat: float, lon: float) -> Optional[str]:
    """Reverse-geocode a coordinate pair into a human-readable label."""
    try:
        geolocator = Nominatim(user_agent=GEOCODE_USER_AGENT, timeout=GEOCODE_TIMEOUT)
        location = geolocator.reverse(
            (lat, lon),
            exactly_one=True,
            language="en",
        )
        if location and location.address:
            parts = [p.strip() for p in location.address.split(",")]
            # Return a compact label: city + country (or full if short)
            if len(parts) >= 3:
                return f"{parts[0]}, {parts[-3]}, {parts[-1]}"
            return location.address
    except (GeocoderTimedOut, GeocoderServiceError) as exc:
        logger.warning("Reverse geocode failed for (%s, %s): %s", lat, lon, exc)
    except Exception as exc:
        logger.warning("Unexpected geocode error for (%s, %s): %s", lat, lon, exc)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

class IngestPipeline:
    """
    Three-stage photo ingestion pipeline.

    Usage (from Celery task)::

        pipeline = IngestPipeline()
        pipeline.run(project_id, job_id)
    """

    def __init__(self) -> None:
        self.storage = StorageService()

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def run(self, project_id: str, job_id: str) -> None:
        """Execute the full ingestion pipeline for a project."""
        logger.info("Starting ingestion pipeline for project=%s job=%s", project_id, job_id)

        project_uuid = uuid.UUID(project_id)
        job_uuid = uuid.UUID(job_id)

        # Stage 1 — EXIF extraction (0-40 %)
        self._update_progress(job_uuid, 0.0)
        photos = self._extract_exif(project_uuid, job_uuid)
        self._update_progress(job_uuid, 40.0)

        # Stage 2 — Trip / event detection (40-70 %)
        self._detect_trips(project_uuid, photos)
        self._update_progress(job_uuid, 70.0)

        # Stage 3 — Face detection & grouping (70-95 %)
        self._detect_faces(project_uuid, job_uuid, photos)
        self._update_progress(job_uuid, 95.0)

        logger.info("Ingestion pipeline complete for project=%s", project_id)

    # ------------------------------------------------------------------
    # Progress helper
    # ------------------------------------------------------------------

    def _update_progress(self, job_id: uuid.UUID, progress: float) -> None:
        """Persist current job progress (0-100)."""
        try:
            with SyncSession() as session:
                job = session.query(Job).filter(Job.id == job_id).first()
                if job:
                    job.progress = min(progress, 100.0)
                    session.commit()
        except Exception as exc:
            logger.error("Failed to update job progress: %s", exc)

    # ==================================================================
    # Stage 1 — EXIF Extraction
    # ==================================================================

    def _extract_exif(
        self, project_id: uuid.UUID, job_id: uuid.UUID
    ) -> list[Photo]:
        """
        Download each photo from S3, parse EXIF data, extract image
        dimensions, and persist metadata to the Photo table.

        Returns the list of refreshed Photo objects for downstream stages.
        """
        with SyncSession() as session:
            photos: list[Photo] = (
                session.query(Photo)
                .filter(Photo.project_id == project_id)
                .all()
            )
            total = len(photos)
            if total == 0:
                logger.warning("No photos found for project %s", project_id)
                return []

            logger.info("Extracting EXIF for %d photos", total)

            for idx, photo in enumerate(photos):
                try:
                    self._process_single_exif(photo)
                except Exception as exc:
                    logger.error(
                        "EXIF extraction failed for photo %s: %s",
                        photo.id,
                        exc,
                    )
                    # Continue processing remaining photos

                # Report granular progress within stage 1 (0 → 40 %)
                if total > 1:
                    pct = 40.0 * (idx + 1) / total
                    self._update_progress(job_id, pct)

            session.commit()

            # Detach-safe: re-query so downstream can use fresh objects
            photos = (
                session.query(Photo)
                .filter(Photo.project_id == project_id)
                .all()
            )
            # Eagerly load attributes we will need later
            for p in photos:
                _ = p.id, p.taken_at, p.latitude, p.longitude, p.s3_key

            return photos

    def _process_single_exif(self, photo: Photo) -> None:
        """Download a photo from storage and extract EXIF into the ORM object."""
        raw_bytes = self.storage.download_file(photo.s3_key)

        # --- Image dimensions via Pillow ---
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            photo.width = img.width
            photo.height = img.height
            photo.mime_type = Image.MIME.get(img.format, photo.mime_type)
        except Exception as exc:
            logger.warning("Pillow could not open photo %s: %s", photo.id, exc)

        # --- EXIF via exifread ---
        try:
            tags = exifread.process_file(io.BytesIO(raw_bytes), details=False)
        except Exception as exc:
            logger.warning("exifread failed for photo %s: %s", photo.id, exc)
            return

        # Date/time
        dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("EXIF DateTimeDigitized")
        if dt_tag:
            photo.taken_at = _parse_exif_datetime(str(dt_tag))

        # GPS coordinates
        gps_lat = tags.get("GPS GPSLatitude")
        gps_lat_ref = tags.get("GPS GPSLatitudeRef")
        gps_lon = tags.get("GPS GPSLongitude")
        gps_lon_ref = tags.get("GPS GPSLongitudeRef")
        if gps_lat and gps_lat_ref and gps_lon and gps_lon_ref:
            photo.latitude = _dms_to_decimal(gps_lat, str(gps_lat_ref))
            photo.longitude = _dms_to_decimal(gps_lon, str(gps_lon_ref))

        # Camera model
        model_tag = tags.get("Image Model")
        if model_tag:
            photo.camera_model = str(model_tag).strip()

        # Focal length
        fl = tags.get("EXIF FocalLength")
        if fl:
            photo.focal_length = _safe_float(fl)

        # ISO
        iso = tags.get("EXIF ISOSpeedRatings")
        if iso:
            photo.iso = _safe_int(iso)

        # Aperture (FNumber)
        fn = tags.get("EXIF FNumber")
        if fn:
            photo.aperture = _safe_float(fn)

        # Shutter speed (ExposureTime as a string fraction)
        ss = tags.get("EXIF ExposureTime")
        if ss:
            photo.shutter_speed = str(ss).strip()

    # ==================================================================
    # Stage 2 — Trip / Event Detection
    # ==================================================================

    def _detect_trips(
        self, project_id: uuid.UUID, photos: list[Photo]
    ) -> None:
        """
        Cluster photos into trips/events using temporal-spatial heuristics.

        Algorithm:
          1. Sort photos by taken_at.
          2. Build a feature matrix of [timestamp_hours, lat, lon].
          3. Run DBSCAN with a custom metric that combines time gap
             and geographic distance.
          4. Reverse-geocode cluster centroids.
          5. Persist Trip rows and link photos.
        """
        # Filter to photos that have a usable timestamp
        dated_photos = [p for p in photos if p.taken_at is not None]
        if not dated_photos:
            logger.info("No dated photos — skipping trip detection")
            self._create_default_trip(project_id, photos)
            return

        dated_photos.sort(key=lambda p: p.taken_at)

        # ---- Build feature vectors ----
        reference_time = dated_photos[0].taken_at
        features: list[list[float]] = []
        valid_photos: list[Photo] = []

        for p in dated_photos:
            hours_since_start = (p.taken_at - reference_time).total_seconds() / 3600.0
            lat = p.latitude if p.latitude is not None else 0.0
            lon = p.longitude if p.longitude is not None else 0.0
            features.append([hours_since_start, lat, lon])
            valid_photos.append(p)

        X = np.array(features)

        # ---- Custom distance for DBSCAN ----
        def _temporal_spatial_distance(a: np.ndarray, b: np.ndarray) -> float:
            """
            Returns the *maximum* of the normalised time gap and geographic
            distance so that exceeding either threshold triggers a split.

            Time component: |dt| / EVENT_TIME_GAP_HOURS  (>=1 means split)
            Geo component:  haversine / EVENT_DISTANCE_KM (>=1 means split)
            """
            time_dist = abs(a[0] - b[0]) / EVENT_TIME_GAP_HOURS

            # If both points lack GPS, treat geo distance as 0
            if (a[1] == 0.0 and a[2] == 0.0) or (b[1] == 0.0 and b[2] == 0.0):
                geo_dist = 0.0
            else:
                geo_dist = _haversine(a[1], a[2], b[1], b[2]) / EVENT_DISTANCE_KM

            return max(time_dist, geo_dist)

        clustering = DBSCAN(
            eps=1.0,
            min_samples=1,
            metric=_temporal_spatial_distance,
        ).fit(X)

        labels = clustering.labels_

        # ---- Group photos by cluster label ----
        clusters: dict[int, list[Photo]] = {}
        for label, photo in zip(labels, valid_photos):
            clusters.setdefault(int(label), []).append(photo)

        # Include undated photos in a catch-all cluster
        undated_photos = [p for p in photos if p.taken_at is None]

        with SyncSession() as session:
            # Remove previous trips for this project to allow re-runs
            session.query(Trip).filter(Trip.project_id == project_id).delete()
            session.flush()

            for label, cluster_photos in sorted(clusters.items()):
                trip = self._build_trip(project_id, cluster_photos, session)
                session.add(trip)
                session.flush()

                for cp in cluster_photos:
                    photo_row = session.query(Photo).filter(Photo.id == cp.id).first()
                    if photo_row:
                        photo_row.trip_id = trip.id

            # Handle undated photos
            if undated_photos:
                fallback_trip = Trip(
                    project_id=project_id,
                    name="Unsorted Photos",
                    photo_count=len(undated_photos),
                )
                session.add(fallback_trip)
                session.flush()
                for up in undated_photos:
                    photo_row = session.query(Photo).filter(Photo.id == up.id).first()
                    if photo_row:
                        photo_row.trip_id = fallback_trip.id

            session.commit()

        logger.info(
            "Detected %d trip(s) for project %s (%d undated photos)",
            len(clusters),
            project_id,
            len(undated_photos),
        )

    def _build_trip(
        self,
        project_id: uuid.UUID,
        cluster_photos: list[Photo],
        session,
    ) -> Trip:
        """Create a Trip object from a cluster of photos."""
        dates = [p.taken_at for p in cluster_photos if p.taken_at]
        lats = [p.latitude for p in cluster_photos if p.latitude is not None]
        lons = [p.longitude for p in cluster_photos if p.longitude is not None]

        start_date = min(dates) if dates else None
        end_date = max(dates) if dates else None
        center_lat = float(np.mean(lats)) if lats else None
        center_lon = float(np.mean(lons)) if lons else None

        # Reverse-geocode the centroid for a human-readable label
        location_label = None
        if center_lat is not None and center_lon is not None:
            location_label = _reverse_geocode(center_lat, center_lon)

        # Build a readable name
        name = self._generate_trip_name(location_label, start_date, end_date)

        return Trip(
            project_id=project_id,
            name=name,
            location_label=location_label,
            start_date=start_date,
            end_date=end_date,
            center_lat=center_lat,
            center_lon=center_lon,
            photo_count=len(cluster_photos),
        )

    @staticmethod
    def _generate_trip_name(
        location_label: Optional[str],
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> str:
        """Produce a concise trip name from location and date range."""
        parts: list[str] = []
        if location_label:
            # Take the first meaningful component (city-level)
            first_part = location_label.split(",")[0].strip()
            parts.append(first_part)
        if start_date:
            if end_date and end_date.date() != start_date.date():
                parts.append(
                    f"{start_date.strftime('%b %d')} – {end_date.strftime('%b %d, %Y')}"
                )
            else:
                parts.append(start_date.strftime("%b %d, %Y"))
        return " — ".join(parts) if parts else "Untitled Trip"

    def _create_default_trip(
        self, project_id: uuid.UUID, photos: list[Photo]
    ) -> None:
        """Fallback: put all photos in a single default trip."""
        if not photos:
            return
        with SyncSession() as session:
            session.query(Trip).filter(Trip.project_id == project_id).delete()
            trip = Trip(
                project_id=project_id,
                name="All Photos",
                photo_count=len(photos),
            )
            session.add(trip)
            session.flush()
            for p in photos:
                photo_row = session.query(Photo).filter(Photo.id == p.id).first()
                if photo_row:
                    photo_row.trip_id = trip.id
            session.commit()

    # ==================================================================
    # Stage 3 — Face Detection & Grouping
    # ==================================================================

    def _detect_faces(
        self,
        project_id: uuid.UUID,
        job_id: uuid.UUID,
        photos: list[Photo],
    ) -> None:
        """
        Detect faces in every photo, generate 128-d encodings, then cluster
        across the entire project so that photos of the same person are linked.
        """
        if not photos:
            return

        if not HAS_FACE_RECOGNITION:
            logger.warning("face_recognition not installed — skipping face detection")
            self._update_progress(job_id, 95.0)
            return

        total = len(photos)
        all_encodings: list[np.ndarray] = []
        encoding_photo_map: list[tuple[uuid.UUID, int]] = []
        # encoding_photo_map stores (photo_id, face_index_within_photo)

        logger.info("Running face detection on %d photos", total)

        with SyncSession() as session:
            for idx, photo in enumerate(photos):
                try:
                    face_data = self._process_single_faces(photo)
                    photo_row = session.query(Photo).filter(Photo.id == photo.id).first()
                    if photo_row and face_data is not None:
                        photo_row.face_count = face_data["count"]
                        if face_data["encodings"]:
                            # Store encodings as JSON-serialisable lists
                            photo_row.face_encodings = [
                                enc.tolist() for enc in face_data["encodings"]
                            ]
                            for fi, enc in enumerate(face_data["encodings"]):
                                all_encodings.append(enc)
                                encoding_photo_map.append((photo.id, fi))
                except Exception as exc:
                    logger.error(
                        "Face detection failed for photo %s: %s", photo.id, exc
                    )

                # Granular progress: stage 3 spans 70 → 95 %
                if total > 1:
                    pct = 70.0 + 25.0 * (idx + 1) / total
                    self._update_progress(job_id, pct)

            session.commit()

        # ---- Cross-photo face clustering ----
        if len(all_encodings) < 2:
            logger.info("Fewer than 2 face encodings — skipping clustering")
            return

        self._cluster_faces(all_encodings, encoding_photo_map)

    def _process_single_faces(self, photo: Photo) -> Optional[dict[str, Any]]:
        """
        Download a photo, detect faces, and return encodings.

        Returns:
            dict with keys ``count`` (int) and ``encodings`` (list of ndarray),
            or None on failure.
        """
        raw_bytes = self.storage.download_file(photo.s3_key)

        # face_recognition expects a numpy array (RGB)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

        # Down-scale large images for speed (face_recognition is CPU-bound)
        max_dim = 1600
        if max(img.width, img.height) > max_dim:
            scale = max_dim / max(img.width, img.height)
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)

        img_array = np.array(img)

        face_locations = face_recognition.face_locations(img_array, model="hog")
        if not face_locations:
            return {"count": 0, "encodings": []}

        encodings = face_recognition.face_encodings(img_array, face_locations)
        return {"count": len(face_locations), "encodings": encodings}

    @staticmethod
    def _cluster_faces(
        all_encodings: list[np.ndarray],
        encoding_photo_map: list[tuple[uuid.UUID, int]],
    ) -> None:
        """
        Cluster face encodings across all project photos using DBSCAN.

        The resulting cluster labels are stored in the Photo.face_encodings
        JSON alongside the raw vectors (as a ``cluster_label`` field on
        each encoding entry).  Downstream consumers can group photos by
        person using these labels.
        """
        X = np.array(all_encodings)

        clustering = DBSCAN(
            eps=FACE_ENCODING_TOLERANCE,
            min_samples=2,
            metric="euclidean",
        ).fit(X)

        labels = clustering.labels_

        # Group by photo so we can batch-update
        photo_labels: dict[uuid.UUID, dict[int, int]] = {}
        for (photo_id, face_idx), label in zip(encoding_photo_map, labels):
            photo_labels.setdefault(photo_id, {})[face_idx] = int(label)

        with SyncSession() as session:
            for photo_id, face_map in photo_labels.items():
                photo_row = session.query(Photo).filter(Photo.id == photo_id).first()
                if not photo_row or not photo_row.face_encodings:
                    continue

                updated_encodings = []
                for fi, enc_list in enumerate(photo_row.face_encodings):
                    entry = {
                        "encoding": enc_list,
                        "cluster_label": face_map.get(fi, -1),
                    }
                    updated_encodings.append(entry)

                photo_row.face_encodings = updated_encodings

            session.commit()

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        logger.info(
            "Face clustering complete: %d person group(s), %d unclustered face(s)",
            n_clusters,
            n_noise,
        )
