"""Perceptual-hash keyframe deduplication + 100% Pure-Algorithmic Text & Visual Feature Descriptors.

Zero external ML/embedding models:
  - Text descriptors: 384-D signed word unigram + character 3-gram feature hashing (typo-tolerant)
  - Visual descriptors: 64-D classical computer vision descriptor (32-bin HSV histogram + 4x4 luminance + 4x4 edge grid)
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import av
import imagehash
import numpy as np
from PIL import Image

from backend.config import KEYFRAMES_DIR

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "at", "for", "with", "about", "by", "from", "as", "into",
    "that", "this", "it", "i", "my", "me", "we", "you", "your", "do", "did",
    "does", "should", "could", "would", "can", "have", "has", "had", "and",
    "or", "but", "if", "so", "how", "what", "where", "when", "who", "which",
}


@dataclass
class KeyframeInfo:
    frame_id: str
    clip_id: str
    timestamp_sec: float
    frame_path: str
    phash: str


def extract_dedup_keyframes(
    media_path: str | Path,
    clip_id: str,
    *,
    clip_start_sec: float = 0.0,
    interval_sec: float = 2.0,
    phash_threshold: int = 8,
    keyframes_dir: Path | None = None,
) -> list[KeyframeInfo]:
    """Sample 1 frame every interval_sec seconds and drop near-duplicates via perceptual hash."""
    src = Path(media_path)
    out_dir = (keyframes_dir or KEYFRAMES_DIR) / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Single image case
    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        with Image.open(src) as img:
            rgb = img.convert("RGB")
            ph = str(imagehash.phash(rgb))
            dest = out_dir / "frame_0000000.jpg"
            rgb.save(dest, format="JPEG", quality=88)
        return [
            KeyframeInfo(
                frame_id=str(uuid.uuid4()),
                clip_id=clip_id,
                timestamp_sec=round(clip_start_sec, 3),
                frame_path=str(dest),
                phash=ph,
            )
        ]

    kept: list[KeyframeInfo] = []
    last_hash: imagehash.ImageHash | None = None
    next_sample_t = 0.0

    with av.open(str(src)) as container:
        v_stream = next((s for s in container.streams if s.type == "video"), None)
        if v_stream is None:
            return []
        tb = float(v_stream.time_base) if v_stream.time_base else 1.0 / 30.0

        for frame in container.decode(v_stream):
            t_local = float(frame.pts * tb) if frame.pts is not None else next_sample_t
            if t_local + 1e-3 < next_sample_t:
                continue

            img = frame.to_image().convert("RGB")
            ph = imagehash.phash(img)
            if last_hash is None or (ph - last_hash) >= phash_threshold:
                abs_ts = round(clip_start_sec + t_local, 3)
                fname = f"frame_{int(abs_ts * 1000):07d}.jpg"
                dest = out_dir / fname
                img.thumbnail((1024, 1024))
                img.save(dest, format="JPEG", quality=86)
                kept.append(
                    KeyframeInfo(
                        frame_id=str(uuid.uuid4()),
                        clip_id=clip_id,
                        timestamp_sec=abs_ts,
                        frame_path=str(dest),
                        phash=str(ph),
                    )
                )
                last_hash = ph

            next_sample_t = t_local + interval_sec

    return kept


class EmbeddingEngine:
    """100% Pure-Algorithmic Feature Descriptor Engine (Zero External ML Models)."""

    TEXT_DIM = 384
    VISUAL_DIM = 64

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Deterministic 384-D signed word + character 3-gram feature hashing."""
        if not texts:
            return np.zeros((0, self.TEXT_DIM), dtype=np.float32)
        return np.vstack([self._hash_text_vec(t, dim=self.TEXT_DIM) for t in texts])

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        """Deterministic 64-D classical CV descriptor (HSV histogram + 4x4 luminance + 4x4 edge grid)."""
        if not image_paths:
            return np.zeros((0, self.VISUAL_DIM), dtype=np.float32)
        return np.vstack([self._classical_image_vec(p) for p in image_paths])

    def encode_visual_query(self, text: str) -> np.ndarray:
        """Map color/lighting terms in a text query into the 64-D classical HSV/luminance space."""
        vec = np.zeros(self.VISUAL_DIM, dtype=np.float32)
        tokens = set(TOKEN_RE.findall((text or "").lower()))
        # Hue bins (0..15): red ~ 0,15; orange ~ 1; yellow ~ 2,3; green ~ 4..7; blue ~ 9..11
        color_bins: dict[str, list[int]] = {
            "red": [0, 15],
            "crimson": [0, 15],
            "orange": [1],
            "yellow": [2, 3],
            "gold": [2, 3],
            "green": [4, 5, 6],
            "blue": [9, 10, 11],
            "purple": [12, 13],
        }
        matched = False
        for word, bins in color_bins.items():
            if word in tokens:
                matched = True
                for b in bins:
                    vec[b] = 1.0
                # Favor saturated colors (S bins 20..23)
                vec[20:24] = 0.5
        if tokens & {"night", "dark", "evening", "dim"}:
            matched = True
            vec[24:26] = 1.0  # low value bins
        if tokens & {"bright", "sunny", "daytime", "daylight", "white"}:
            matched = True
            vec[29:32] = 1.0  # high value bins
        if not matched:
            return vec
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    @staticmethod
    def _hash_text_vec(text: str, dim: int = 384) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        tokens = [
            t for t in TOKEN_RE.findall((text or "").lower())
            if len(t) > 1 and t not in STOPWORDS
        ]
        for tok in tokens:
            # Word unigram (weight 2.0)
            h = int(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[h % dim] += 2.0 if ((h >> 16) & 1) == 0 else -2.0
            # Character 3-grams (weight 1.0) for typo tolerance
            if len(tok) >= 3:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    g = padded[i : i + 3]
                    hg = int(hashlib.blake2b(f"c:{g}".encode("utf-8"), digest_size=8).hexdigest(), 16)
                    vec[hg % dim] += 1.0 if ((hg >> 16) & 1) == 0 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    @staticmethod
    def _classical_image_vec(image_path: str | Path) -> np.ndarray:
        try:
            with Image.open(image_path) as im:
                rgb = im.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
                hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
                gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
        except Exception:
            return np.zeros(64, dtype=np.float32)

        h_hist, _ = np.histogram(hsv[:, :, 0], bins=16, range=(0.0, 1.0))
        s_hist, _ = np.histogram(hsv[:, :, 1], bins=8, range=(0.0, 1.0))
        v_hist, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0.0, 1.0))

        # 4x4 spatial luminance grid (16-D)
        lum_grid = gray.reshape(4, 24, 4, 24).mean(axis=(1, 3)).flatten()

        # 4x4 spatial gradient magnitude grid (16-D)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        grad = np.hypot(gx, gy)
        edge_grid = grad.reshape(4, 24, 4, 24).mean(axis=(1, 3)).flatten()

        vec = np.concatenate(
            [
                h_hist.astype(np.float32) / max(1.0, float(h_hist.sum())),
                s_hist.astype(np.float32) / max(1.0, float(s_hist.sum())),
                v_hist.astype(np.float32) / max(1.0, float(v_hist.sum())),
                lum_grid.astype(np.float32) * 0.35,
                edge_grid.astype(np.float32) * 0.50,
            ]
        )
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


_ENGINE: EmbeddingEngine | None = None


def get_embedding_engine() -> EmbeddingEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = EmbeddingEngine()
    return _ENGINE
