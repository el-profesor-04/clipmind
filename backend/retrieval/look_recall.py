"""Live 'Look & Recall' Glasses Mode: Classical Visual Descriptor Matching + Meta Muse Ember 1.0 HUD."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import get_settings
from backend.db import blob_to_vec, get_conn
from backend.ingest.keyframes import get_embedding_engine
from backend.model_client import ModelClient


LOOK_SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "what_i_see": {
            "type": "string",
            "description": "1-sentence description of what is in the live camera frame.",
        },
        "memory_connection": {
            "type": "string",
            "description": "How this live view connects to the matched past memory clips (or honestly state if unrelated).",
        },
        "actionable_whisper": {
            "type": "string",
            "description": "Short Ray-Ban Meta style HUD whisper (<= 20 words) for the user.",
        },
        "is_confident_match": {"type": "boolean"},
    },
    "required": [
        "what_i_see",
        "memory_connection",
        "actionable_whisper",
        "is_confident_match",
    ],
}


def search_memory_by_image(
    image_path: str | Path,
    *,
    top_k: int = 4,
    db_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Encode a live camera frame with classical HSV+spatial descriptors and score every indexed keyframe (<20ms)."""
    t0 = time.perf_counter()
    embedder = get_embedding_engine()
    q_vec = embedder.encode_images([image_path])[0]

    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.clip_id, f.timestamp_sec, f.frame_path, f.vector_blob
            FROM frame_embeddings f
            """
        ).fetchall()

    if not rows:
        return [], int((time.perf_counter() - t0) * 1000)

    mat = np.vstack([blob_to_vec(r["vector_blob"]) for r in rows])
    if mat.shape[1] != q_vec.shape[0]:
        return [], int((time.perf_counter() - t0) * 1000)

    scores = mat @ q_vec
    best_by_clip: dict[str, tuple[float, float, str]] = {}
    for row, sc in zip(rows, scores):
        cid = row["clip_id"]
        s = float(sc)
        if cid not in best_by_clip or s > best_by_clip[cid][0]:
            best_by_clip[cid] = (s, float(row["timestamp_sec"]), str(row["frame_path"]))

    ranked = sorted(best_by_clip.items(), key=lambda x: x[1][0], reverse=True)[:top_k]
    clip_ids = [cid for cid, _ in ranked]
    placeholders = ",".join("?" for _ in clip_ids)

    with get_conn(db_path) as conn:
        meta_rows = conn.execute(
            f"""
            SELECT c.*, v.filename, v.media_type
            FROM clips c
            JOIN videos v ON v.video_id = c.video_id
            WHERE c.clip_id IN ({placeholders})
            """,
            clip_ids,
        ).fetchall()
    by_id = {r["clip_id"]: dict(r) for r in meta_rows}

    matches: list[dict[str, Any]] = []
    for cid, (score, best_ts, best_frame) in ranked:
        clip = by_id.get(cid)
        if not clip:
            continue
        matches.append(
            {
                "clip_id": cid,
                "video_id": clip["video_id"],
                "filename": clip["filename"],
                "media_type": clip["media_type"],
                "start_sec": clip["start_sec"],
                "end_sec": clip["end_sec"],
                "best_frame_ts": best_ts,
                "thumbnail_path": best_frame or clip["thumbnail_path"],
                "context_tag": clip["context_tag"],
                "summary": clip["summary"],
                "ocr_text": clip["ocr_text"],
                "similarity": round(score, 4),
                "similarity_pct": round(max(0.0, min(100.0, score * 100.0)), 1),
            }
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return matches, elapsed_ms


def look_and_recall(
    image_bytes: bytes,
    *,
    question: str = "",
    deep_analyze: bool = True,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Full Live Glasses 'Look & Recall' pass: <20ms classical visual match + Muse Ember 1.0 HUD."""
    with tempfile.TemporaryDirectory(prefix="clipmind_look_") as tmpdir:
        frame_path = Path(tmpdir) / "live_frame.jpg"
        frame_path.write_bytes(image_bytes)

        matches, match_ms = search_memory_by_image(frame_path, top_k=4, db_path=db_path)

        synthesis: dict[str, Any] = {
            "what_i_see": "",
            "memory_connection": "",
            "actionable_whisper": "",
            "is_confident_match": bool(matches and matches[0]["similarity"] >= 0.55),
        }

        if deep_analyze:
            settings = get_settings()
            client = ModelClient(settings=settings, db_path=db_path)
            top_context = [
                {
                    "filename": m["filename"],
                    "timestamp": f"{m['start_sec']:.1f}s-{m['end_sec']:.1f}s",
                    "similarity_pct": m["similarity_pct"],
                    "context_tag": m["context_tag"],
                    "summary": m["summary"],
                    "ocr_text": m["ocr_text"],
                }
                for m in matches[:3]
            ]
            prompt = (
                "You are ClipMind's live Ray-Ban Meta smart-glasses copilot.\n"
                "Look at this live camera frame from the user's current view.\n"
                f"User's spoken/typed question: {question or 'Have I seen this before in my memories?'}\n\n"
                f"Top visual memory matches from ClipMind classical keyframe radar (sorted by similarity):\n{top_context}\n\n"
                "Compare what is ACTUALLY in the live camera frame with the top memory matches.\n"
                "If the live frame genuinely matches one of the past clips (same scene, object, workout, car, place, or topic), "
                "set is_confident_match=true and give a crisp, helpful Ray-Ban HUD whisper (<=20 words) citing the exact past memory.\n"
                "If it does NOT genuinely match any past clip, set is_confident_match=false and honestly describe what you see."
            )
            res = client.analyze_clip(
                mp4_path=None,
                keyframes=[(0.0, str(frame_path))],
                audio_path=None,
                prompt=prompt,
                json_schema=LOOK_SYNTHESIS_SCHEMA,
                effort="low",
                prompt_type="look_recall",
            )
            synthesis = {
                "what_i_see": str(res.get("what_i_see", "")).strip(),
                "memory_connection": str(res.get("memory_connection", "")).strip(),
                "actionable_whisper": str(res.get("actionable_whisper", "")).strip(),
                "is_confident_match": bool(res.get("is_confident_match", False)),
            }

        return {
            "visual_match_ms": match_ms,
            "matches": matches,
            "hud": synthesis,
        }
