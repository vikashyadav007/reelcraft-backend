"""
AI Photo Curation Pipeline for ReelCraft.

Scores every photo using local ML models (no API cost) and auto-selects
the best ones per trip to produce a 30-60 second reel.

Scoring stages:
  1. Technical Quality  (MUSIQ via pyiqa + Laplacian blur detection)
  2. Aesthetic Score    (NIMA via pyiqa)
  3. Scene Classification (CLIP ViT-B/32 zero-shot)
  4. Duplicate Detection  (CLIP embeddings + cosine similarity)
  5. Face Quality         (from existing Photo metadata)
  6. Composite Score & Smart Selection
"""

from __future__ import annotations

import io
import logging
import uuid
from collections import defaultdict
from typing import Optional

import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import open_clip
    import pyiqa
    import torch
    HAS_ML = True
except ImportError:
    HAS_ML = False
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.models.models import Job, JobStatus, Photo, Trip
from app.services.storage import StorageService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCENE_LABELS: list[str] = [
    "landscape",
    "portrait",
    "food",
    "architecture",
    "group photo",
    "selfie",
    "sunset",
    "beach",
    "mountain",
    "city street",
    "wildlife",
    "indoor",
    "night scene",
    "water or ocean",
    "garden or park",
]

# Laplacian variance threshold: below this the image is considered blurry.
BLUR_LAPLACIAN_THRESHOLD: float = 100.0

# Minimum number of photos to select even from a very small trip.
MIN_SELECTION_PER_TRIP: int = 3

# Composite score weights.
W_AESTHETIC: float = 0.35
W_TECHNICAL: float = 0.25
W_FACE: float = 0.20
W_UNIQUENESS: float = 0.10
W_DIVERSITY: float = 0.10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _clamp(value: float, lo: float = 0.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, value))


def _load_image_pil(image_bytes: bytes) -> Image.Image:
    """Load raw bytes into an RGB PIL Image."""
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def _load_image_cv2(image_bytes: bytes) -> np.ndarray:
    """Load raw bytes into an OpenCV BGR ndarray."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cv2.imdecode returned None -- corrupt image data?")
    return img


# ---------------------------------------------------------------------------
# Model Loader  (singleton-style, heavy models loaded once per worker)
# ---------------------------------------------------------------------------

class _ModelCache:
    """Lazy-loaded, process-wide model cache so Celery workers share weights."""

    def __init__(self) -> None:
        self._device = None
        self._musiq = None
        self._nima = None
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._text_features = None

    @property
    def device(self) -> torch.device:
        if self._device is None:
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
            logger.info("Curation pipeline using device: %s", self._device)
        return self._device

    # -- pyiqa models -------------------------------------------------------

    @property
    def musiq(self):
        if self._musiq is None:
            logger.info("Loading MUSIQ model (technical quality)...")
            self._musiq = pyiqa.create_metric("musiq", device=self.device)
        return self._musiq

    @property
    def nima(self):
        if self._nima is None:
            logger.info("Loading NIMA model (aesthetic quality)...")
            self._nima = pyiqa.create_metric("nima", device=self.device)
        return self._nima

    # -- CLIP ---------------------------------------------------------------

    def _load_clip(self) -> None:
        if self._clip_model is not None:
            return
        logger.info("Loading CLIP ViT-B/32 model...")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai",
        )
        model = model.to(self.device).eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self._clip_model = model
        self._clip_preprocess = preprocess
        self._clip_tokenizer = tokenizer

        # Pre-encode scene label text features once.
        prompts = [f"a photo of {label}" for label in SCENE_LABELS]
        tokens = tokenizer(prompts).to(self.device)
        with torch.no_grad():
            text_feats = model.encode_text(tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        self._text_features = text_feats

    @property
    def clip_model(self):
        self._load_clip()
        return self._clip_model

    @property
    def clip_preprocess(self):
        self._load_clip()
        return self._clip_preprocess

    @property
    def text_features(self) -> torch.Tensor:
        self._load_clip()
        assert self._text_features is not None
        return self._text_features


# Singleton instance -- survives across Celery task invocations in the same
# worker process.  Only instantiate if ML libs are available.
_models = _ModelCache() if HAS_ML else None


# ---------------------------------------------------------------------------
# CurationPipeline
# ---------------------------------------------------------------------------

class CurationPipeline:
    """Score every photo in a project and auto-select the best per trip."""

    def __init__(self) -> None:
        settings = get_settings()
        self.top_n: int = settings.CURATION_TOP_N
        self.dup_threshold: float = settings.DUPLICATE_THRESHOLD

        # Sync DB session (Celery workers cannot use asyncpg).
        engine = create_engine(settings.DATABASE_URL_SYNC)
        self.SessionFactory = sessionmaker(bind=engine)

        self.storage = StorageService()

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def run(self, project_id: str, job_id: str) -> None:
        """Execute the full curation pipeline for *project_id*."""
        if not HAS_ML:
            logger.error(
                "ML dependencies (pyiqa, open_clip, torch) not installed. "
                "Cannot run curation pipeline. Install full requirements.txt."
            )
            raise ImportError("ML dependencies not installed for curation pipeline")

        pid = uuid.UUID(project_id)
        jid = uuid.UUID(job_id)

        with self.SessionFactory() as session:
            photos: list[Photo] = (
                session.query(Photo)
                .filter(Photo.project_id == pid)
                .order_by(Photo.taken_at.asc().nullslast(), Photo.created_at.asc())
                .all()
            )

            if not photos:
                logger.warning("Project %s has no photos -- nothing to curate.", project_id)
                self._update_job(session, jid, progress=100.0)
                return

            total = len(photos)
            logger.info("Curating %d photos for project %s", total, project_id)

            # ---------------------------------------------------------------
            # Stage 1-3: Per-photo scoring (technical, aesthetic, scene/CLIP)
            # ---------------------------------------------------------------
            embeddings: dict[uuid.UUID, np.ndarray] = {}

            for idx, photo in enumerate(photos):
                try:
                    image_bytes = self.storage.download_file(photo.s3_key)
                except Exception:
                    logger.exception(
                        "Failed to download photo %s (key=%s); skipping scoring.",
                        photo.id, photo.s3_key,
                    )
                    # Give zeroed scores so it sinks to the bottom.
                    photo.technical_score = 0.0
                    photo.aesthetic_score = 0.0
                    photo.scene_type = "unknown"
                    photo.is_blurry = True
                    continue

                pil_img = _load_image_pil(image_bytes)

                # -- Technical Quality (MUSIQ + blur) -----------------------
                photo.technical_score = self._score_technical(pil_img, image_bytes)

                # -- Aesthetic Score (NIMA) ---------------------------------
                photo.aesthetic_score = self._score_aesthetic(pil_img)

                # -- Scene Classification + CLIP embedding ------------------
                scene, embedding = self._classify_scene(pil_img)
                photo.scene_type = scene
                photo.clip_embedding = embedding.tolist()
                embeddings[photo.id] = embedding

                # -- Face score (from existing metadata) --------------------
                photo.face_score = self._score_faces(photo)

                # Progress: stages 1-3 take ~80% of total time.
                progress = ((idx + 1) / total) * 80.0
                if idx % 5 == 0 or idx == total - 1:
                    self._update_job(session, jid, progress=progress)

            session.flush()

            # ---------------------------------------------------------------
            # Stage 4: Duplicate detection (CLIP cosine similarity)
            # ---------------------------------------------------------------
            logger.info("Running duplicate detection...")
            self._detect_duplicates(session, photos, embeddings)
            self._update_job(session, jid, progress=85.0)

            # ---------------------------------------------------------------
            # Stage 5: Uniqueness scores
            # ---------------------------------------------------------------
            logger.info("Computing uniqueness scores...")
            self._compute_uniqueness(photos, embeddings)
            self._update_job(session, jid, progress=90.0)

            # ---------------------------------------------------------------
            # Stage 6: Composite score & smart selection
            # ---------------------------------------------------------------
            logger.info("Computing composite scores and selecting photos...")
            self._compute_composite_scores(photos)
            self._smart_select(session, photos, pid)
            self._update_job(session, jid, progress=98.0)

            # Persist everything.
            session.commit()
            logger.info("Curation complete for project %s", project_id)

    # ------------------------------------------------------------------
    # Stage 1: Technical quality
    # ------------------------------------------------------------------

    def _score_technical(self, pil_img: Image.Image, raw_bytes: bytes) -> float:
        """Return a 0-10 technical quality score (MUSIQ + blur penalty)."""
        try:
            # MUSIQ returns a score roughly in [0, 100].
            musiq_raw: float = self._run_pyiqa(_models.musiq, pil_img)
            musiq_normed = _clamp(musiq_raw / 10.0)  # map to 0-10
        except Exception:
            logger.exception("MUSIQ scoring failed; defaulting to 5.0")
            musiq_normed = 5.0

        # Blur detection via Laplacian variance.
        try:
            cv_img = _load_image_cv2(raw_bytes)
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if lap_var < BLUR_LAPLACIAN_THRESHOLD:
                # Linearly scale penalty: variance 0 -> -3, at threshold -> 0
                penalty = 3.0 * (1.0 - lap_var / BLUR_LAPLACIAN_THRESHOLD)
                musiq_normed = _clamp(musiq_normed - penalty)
        except Exception:
            logger.exception("Blur detection failed; skipping penalty.")

        return round(musiq_normed, 4)

    # ------------------------------------------------------------------
    # Stage 2: Aesthetic quality
    # ------------------------------------------------------------------

    def _score_aesthetic(self, pil_img: Image.Image) -> float:
        """Return a 0-10 aesthetic score via NIMA."""
        try:
            # NIMA outputs a mean opinion score roughly in [1, 10].
            raw: float = self._run_pyiqa(_models.nima, pil_img)
            return round(_clamp(raw), 4)
        except Exception:
            logger.exception("NIMA scoring failed; defaulting to 5.0")
            return 5.0

    # ------------------------------------------------------------------
    # Stage 3: Scene classification + CLIP embedding
    # ------------------------------------------------------------------

    def _classify_scene(self, pil_img: Image.Image) -> tuple[str, np.ndarray]:
        """Zero-shot classify scene and return (label, embedding)."""
        try:
            img_tensor = _models.clip_preprocess(pil_img).unsqueeze(0).to(_models.device)
            with torch.no_grad():
                image_features = _models.clip_model.encode_image(img_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            embedding_np: np.ndarray = image_features.cpu().numpy().flatten().astype(np.float32)

            # Zero-shot classification.
            similarity = (image_features @ _models.text_features.T).squeeze(0)
            best_idx = similarity.argmax().item()
            label = SCENE_LABELS[best_idx]

            return label, embedding_np
        except Exception:
            logger.exception("CLIP scene classification failed; defaulting.")
            return "unknown", np.zeros(512, dtype=np.float32)

    # ------------------------------------------------------------------
    # Stage 4: Duplicate detection
    # ------------------------------------------------------------------

    def _detect_duplicates(
        self,
        session: Session,
        photos: list[Photo],
        embeddings: dict[uuid.UUID, np.ndarray],
    ) -> None:
        """Mark near-duplicate photos.  Keep the one with the highest
        combined (technical + aesthetic) score; mark the rest."""

        # Build index of photos that have embeddings.
        indexed: list[tuple[Photo, np.ndarray]] = []
        for p in photos:
            emb = embeddings.get(p.id)
            if emb is not None and np.linalg.norm(emb) > 0:
                indexed.append((p, emb))

        n = len(indexed)
        if n < 2:
            return

        # Pre-stack for vectorised dot product.
        emb_matrix = np.stack([e for _, e in indexed])  # (N, D)

        # Normalise rows (should already be unit but be safe).
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        emb_matrix = emb_matrix / norms

        sim_matrix = emb_matrix @ emb_matrix.T  # (N, N)

        # Union-Find to group duplicates.
        parent: list[int] = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            for j in range(i + 1, n):
                if sim_matrix[i, j] >= self.dup_threshold:
                    union(i, j)

        # Group by root.
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)

        for members in groups.values():
            if len(members) < 2:
                continue

            # Pick the best photo in the duplicate group.
            def _quality(idx: int) -> float:
                p = indexed[idx][0]
                return (p.technical_score or 0.0) + (p.aesthetic_score or 0.0)

            members.sort(key=_quality, reverse=True)
            best_photo = indexed[members[0]][0]

            for m in members[1:]:
                dup_photo = indexed[m][0]
                dup_photo.is_duplicate = True
                dup_photo.duplicate_of_id = best_photo.id
                logger.debug(
                    "Photo %s marked as duplicate of %s (sim=%.4f)",
                    dup_photo.id, best_photo.id,
                    sim_matrix[members[0], m],
                )

    # ------------------------------------------------------------------
    # Stage 5: Uniqueness score
    # ------------------------------------------------------------------

    def _compute_uniqueness(
        self,
        photos: list[Photo],
        embeddings: dict[uuid.UUID, np.ndarray],
    ) -> None:
        """Assign a uniqueness score (0-10) to each photo.

        A photo that is very similar to many others gets a lower score.
        A photo that is distinct from the rest gets a higher score.
        """
        valid: list[tuple[Photo, np.ndarray]] = []
        for p in photos:
            emb = embeddings.get(p.id)
            if emb is not None and np.linalg.norm(emb) > 0:
                valid.append((p, emb))
            else:
                p.uniqueness_score = 5.0  # neutral default

        if len(valid) < 2:
            for p, _ in valid:
                p.uniqueness_score = 10.0
            return

        emb_matrix = np.stack([e for _, e in valid])
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        emb_matrix = emb_matrix / norms
        sim_matrix = emb_matrix @ emb_matrix.T

        for i, (photo, _) in enumerate(valid):
            # Average similarity to all *other* photos.
            sims = np.concatenate([sim_matrix[i, :i], sim_matrix[i, i + 1:]])
            avg_sim = float(sims.mean()) if len(sims) > 0 else 0.0
            # Low average similarity -> high uniqueness.  Map [0.5..1.0] -> [10..0].
            uniqueness = _clamp((1.0 - avg_sim) * 20.0)  # generous scale
            photo.uniqueness_score = round(uniqueness, 4)

    # ------------------------------------------------------------------
    # Stage 6a: Composite scores
    # ------------------------------------------------------------------

    def _compute_composite_scores(self, photos: list[Photo]) -> None:
        """Compute the weighted composite score for every photo."""
        # First pass: compute scene diversity bonuses within each trip.
        trip_scene_counts: dict[Optional[uuid.UUID], dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for p in photos:
            if p.scene_type:
                trip_scene_counts[p.trip_id][p.scene_type] += 1

        for p in photos:
            scene_count = trip_scene_counts.get(p.trip_id, {}).get(p.scene_type, 1)
            # Rarer scene types within the trip get a higher bonus.
            total_in_trip = sum(trip_scene_counts.get(p.trip_id, {}).values()) or 1
            rarity = 1.0 - (scene_count / total_in_trip)
            p.scene_diversity_bonus = round(_clamp(rarity * 10.0), 4)

        # Second pass: composite.
        for p in photos:
            p.composite_score = round(
                W_AESTHETIC * (p.aesthetic_score or 0.0)
                + W_TECHNICAL * (p.technical_score or 0.0)
                + W_FACE * (p.face_score or 0.0)
                + W_UNIQUENESS * (p.uniqueness_score or 0.0)
                + W_DIVERSITY * (p.scene_diversity_bonus or 0.0),
                4,
            )

    # ------------------------------------------------------------------
    # Stage 6b: Smart selection
    # ------------------------------------------------------------------

    def _smart_select(
        self,
        session: Session,
        photos: list[Photo],
        project_id: uuid.UUID,
    ) -> None:
        """Select the best photos, enforcing diversity and temporal coverage.

        Rules:
        - Skip duplicates (is_duplicate=True).
        - Skip photos with user_override=True (user already decided).
        - Select up to ``self.top_n`` photos total across all trips.
        - Within each trip, ensure scene-type diversity and temporal spread.
        """
        # Reset previous auto-selections (preserve user overrides).
        for p in photos:
            if not p.user_override:
                p.is_selected = False
                p.is_hero_shot = False
                p.selection_rank = None

        # Group eligible photos by trip.
        trips: dict[Optional[uuid.UUID], list[Photo]] = defaultdict(list)
        for p in photos:
            if p.is_duplicate or p.user_override:
                continue
            trips[p.trip_id].append(p)

        # Determine per-trip budget (proportional to photo count).
        total_eligible = sum(len(v) for v in trips.values())
        budget: dict[Optional[uuid.UUID], int] = {}
        remaining_budget = self.top_n

        for tid, trip_photos in trips.items():
            if total_eligible == 0:
                budget[tid] = 0
            else:
                raw = int(round(self.top_n * len(trip_photos) / total_eligible))
                budget[tid] = max(MIN_SELECTION_PER_TRIP, raw)

        # Clamp total to top_n.
        total_budgeted = sum(budget.values())
        if total_budgeted > self.top_n and trips:
            # Proportionally shrink, but keep at least MIN_SELECTION_PER_TRIP.
            scale = self.top_n / total_budgeted
            for tid in budget:
                budget[tid] = max(
                    MIN_SELECTION_PER_TRIP,
                    int(budget[tid] * scale),
                )

        selected: list[Photo] = []

        for tid, trip_photos in trips.items():
            trip_budget = budget.get(tid, self.top_n)

            # Sort by composite score descending.
            ranked = sorted(
                trip_photos,
                key=lambda p: p.composite_score or 0.0,
                reverse=True,
            )

            chosen: list[Photo] = []
            scene_counts: dict[str, int] = defaultdict(int)

            # Greedy selection with diversity constraint:
            # Do not let any single scene type exceed 40% of the trip's budget.
            max_per_scene = max(2, int(trip_budget * 0.4))

            for photo in ranked:
                if len(chosen) >= trip_budget:
                    break
                scene = photo.scene_type or "unknown"
                if scene_counts[scene] >= max_per_scene:
                    continue
                chosen.append(photo)
                scene_counts[scene] += 1

            # If budget not met, relax the diversity constraint and fill.
            if len(chosen) < trip_budget:
                chosen_ids = {p.id for p in chosen}
                for photo in ranked:
                    if len(chosen) >= trip_budget:
                        break
                    if photo.id not in chosen_ids:
                        chosen.append(photo)
                        chosen_ids.add(photo.id)

            # Enforce temporal coverage: ensure we have photos from the
            # beginning, middle, and end of the trip.
            if len(chosen) >= 3:
                chosen = self._enforce_temporal_coverage(chosen, ranked, trip_budget)

            selected.extend(chosen)

        # Sort globally by composite score to assign final ranks.
        selected.sort(key=lambda p: p.composite_score or 0.0, reverse=True)

        for rank, photo in enumerate(selected, start=1):
            photo.is_selected = True
            photo.selection_rank = rank
            if rank == 1:
                photo.is_hero_shot = True

        logger.info(
            "Selected %d / %d photos (top_n=%d)",
            len(selected), len(photos), self.top_n,
        )

    # ------------------------------------------------------------------
    # Temporal coverage helper
    # ------------------------------------------------------------------

    @staticmethod
    def _enforce_temporal_coverage(
        chosen: list[Photo],
        all_ranked: list[Photo],
        budget: int,
    ) -> list[Photo]:
        """Ensure the selection includes photos from the beginning, middle,
        and end thirds of the trip's timeline."""

        # Sort all ranked photos by taken_at (photos without timestamps go
        # to the end to avoid disrupting ordering).
        timed = [p for p in all_ranked if p.taken_at is not None]
        if len(timed) < 3:
            return chosen  # Not enough temporal info to enforce.

        timed.sort(key=lambda p: p.taken_at)
        third = len(timed) // 3
        segments = [
            timed[:third],                # beginning
            timed[third: 2 * third],      # middle
            timed[2 * third:],            # end
        ]

        chosen_ids = {p.id for p in chosen}

        for segment in segments:
            # Check if at least one photo from this segment is selected.
            has_representative = any(p.id in chosen_ids for p in segment)
            if has_representative:
                continue
            # Pick the best-scoring photo from this segment.
            segment_sorted = sorted(
                segment,
                key=lambda p: p.composite_score or 0.0,
                reverse=True,
            )
            for candidate in segment_sorted:
                if candidate.is_duplicate:
                    continue
                if candidate.id in chosen_ids:
                    continue
                # If over budget, swap out the lowest-scoring chosen photo.
                if len(chosen) >= budget:
                    chosen.sort(key=lambda p: p.composite_score or 0.0)
                    # Do not swap if the candidate is worse than the weakest.
                    weakest = chosen[0]
                    if (candidate.composite_score or 0.0) <= (weakest.composite_score or 0.0):
                        break
                    chosen_ids.discard(weakest.id)
                    chosen.remove(weakest)
                chosen.append(candidate)
                chosen_ids.add(candidate.id)
                break

        return chosen

    # ------------------------------------------------------------------
    # Face score
    # ------------------------------------------------------------------

    @staticmethod
    def _score_faces(photo: Photo) -> float:
        """Derive a 0-10 face score from existing Photo metadata.

        Heuristic:
        - 0 faces  -> 5.0  (neutral; not every good photo has faces)
        - 1 face   -> 7.0  (portrait)
        - 2 faces  -> 8.0  (couple)
        - 3-5      -> 9.0  (group)
        - 6+       -> 8.0  (large group, harder to compose well)
        """
        count = photo.face_count or 0
        if count == 0:
            return 5.0
        elif count == 1:
            return 7.0
        elif count == 2:
            return 8.0
        elif count <= 5:
            return 9.0
        else:
            return 8.0

    # ------------------------------------------------------------------
    # pyiqa helper
    # ------------------------------------------------------------------

    @staticmethod
    def _run_pyiqa(metric, pil_img: Image.Image) -> float:
        """Run a pyiqa metric on a PIL Image and return a float."""
        # pyiqa metrics accept PIL Images directly via their __call__.
        # Some also accept tensors.  We rely on the library's own transform.
        score = metric(pil_img)
        # Score may be a tensor; extract scalar.
        if isinstance(score, torch.Tensor):
            return float(score.item())
        return float(score)

    # ------------------------------------------------------------------
    # Job progress helper
    # ------------------------------------------------------------------

    @staticmethod
    def _update_job(session: Session, job_id: uuid.UUID, progress: float) -> None:
        """Update the Job row's progress column within the existing session."""
        job = session.query(Job).filter(Job.id == job_id).first()
        if job:
            job.progress = round(progress, 2)
            session.flush()
