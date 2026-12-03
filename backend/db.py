"""SQLite database schema, FTS5 index, entity graph, embeddings store, and cost ledger."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from backend.config import get_settings


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    media_type TEXT NOT NULL DEFAULT 'video',
    recorded_at TEXT,
    gps_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    clip_index INTEGER NOT NULL DEFAULT 0,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    mp4_path TEXT NOT NULL,
    thumbnail_path TEXT,
    summary TEXT NOT NULL DEFAULT '',
    ocr_text TEXT NOT NULL DEFAULT '',
    spoken_quotes TEXT NOT NULL DEFAULT '',
    audio_cues TEXT NOT NULL DEFAULT '',
    context_tag TEXT NOT NULL DEFAULT '',
    refined_facts TEXT NOT NULL DEFAULT '',
    lat REAL,
    lon REAL,
    location_note TEXT,
    raw_json TEXT,
    indexed_by TEXT NOT NULL DEFAULT 'unknown',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clips_video_id ON clips(video_id);
CREATE INDEX IF NOT EXISTS idx_clips_context_tag ON clips(context_tag);

CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
    clip_id UNINDEXED,
    summary,
    ocr_text,
    spoken_quotes,
    audio_cues,
    context_tag,
    refined_facts,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS clip_text_embeddings (
    clip_id TEXT PRIMARY KEY REFERENCES clips(clip_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS frame_embeddings (
    frame_id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL,
    frame_path TEXT NOT NULL,
    phash TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frame_embeddings_clip_id ON frame_embeddings(clip_id);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'other',
    UNIQUE(canonical_name, entity_type)
);

CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(canonical_name);

CREATE TABLE IF NOT EXISTS clip_entities (
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    PRIMARY KEY (clip_id, entity_id)
);

CREATE INDEX IF NOT EXISTS idx_clip_entities_entity_id ON clip_entities(entity_id);

CREATE TABLE IF NOT EXISTS memory_refinements (
    refinement_id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    refined_facts TEXT NOT NULL,
    source_query TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_refinements_clip_id ON memory_refinements(clip_id);

CREATE TABLE IF NOT EXISTS open_loops (
    loop_id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    loop_type TEXT NOT NULL DEFAULT 'reminder',
    title TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    object_name TEXT NOT NULL DEFAULT '',
    last_seen_location TEXT NOT NULL DEFAULT '',
    timestamp_sec REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_open_loops_status ON open_loops(status);
CREATE INDEX IF NOT EXISTS idx_open_loops_clip_id ON open_loops(clip_id);

CREATE TABLE IF NOT EXISTS cost_ledger (
    call_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_type TEXT NOT NULL,
    reasoning_effort TEXT NOT NULL DEFAULT 'none',
    clip_id TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    over_200k INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_cost_ledger_timestamp ON cost_ledger(timestamp);
CREATE INDEX IF NOT EXISTS idx_cost_ledger_provider ON cost_ledger(provider);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return get_settings().db_path


@contextmanager
def get_conn(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with get_conn(path) as conn:
        conn.executescript(SCHEMA_SQL)
    return path


def vec_to_blob(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr.tobytes()


def blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def log_api_cost(
    *,
    provider: str,
    model: str,
    prompt_type: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: int = 0,
    reasoning_effort: str = "none",
    clip_id: str | None = None,
    over_200k: bool = False,
    db_path: Path | str | None = None,
) -> str:
    call_id = str(uuid.uuid4())
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO cost_ledger (
                call_id, timestamp, provider, model, prompt_type, reasoning_effort,
                clip_id, input_tokens, cached_input_tokens, output_tokens,
                cost_usd, latency_ms, over_200k
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_id,
                _utc_now(),
                provider,
                model,
                prompt_type,
                reasoning_effort,
                clip_id,
                int(input_tokens),
                int(cached_input_tokens),
                int(output_tokens),
                float(cost_usd),
                int(latency_ms),
                1 if over_200k else 0,
            ),
        )
    return call_id


def get_total_spend_usd(
    provider: str | None = "ember", db_path: Path | str | None = None
) -> float:
    with get_conn(db_path) as conn:
        if provider is None:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM cost_ledger"
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM cost_ledger WHERE provider = ?",
                (provider,),
            ).fetchone()
        return float(row["total"]) if row else 0.0


def get_cost_stats(db_path: Path | str | None = None) -> dict[str, Any]:
    settings = get_settings()
    with get_conn(db_path) as conn:
        ember_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                COALESCE(SUM(cached_input_tokens), 0) AS total_cached_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd
            FROM cost_ledger
            WHERE provider = 'ember'
            """
        ).fetchone()
        all_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd
            FROM cost_ledger
            """
        ).fetchone()
        media_row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT video_id) AS total_videos,
                COUNT(*) AS total_clips,
                COALESCE(SUM(duration_sec), 0.0) AS total_duration_sec
            FROM clips
            """
        ).fetchone()
        frame_row = conn.execute(
            "SELECT COUNT(*) AS total_frames FROM frame_embeddings"
        ).fetchone()
        entity_row = conn.execute(
            "SELECT COUNT(*) AS total_entities FROM entities"
        ).fetchone()
        refinement_row = conn.execute(
            "SELECT COUNT(*) AS total_refinements FROM memory_refinements"
        ).fetchone()
        recent_calls = conn.execute(
            """
            SELECT call_id, timestamp, provider, model, prompt_type, reasoning_effort,
                   clip_id, input_tokens, cached_input_tokens, output_tokens,
                   cost_usd, latency_ms, over_200k
            FROM cost_ledger
            ORDER BY timestamp DESC
            LIMIT 50
            """
        ).fetchall()

    total_duration_sec = float(media_row["total_duration_sec"])
    indexed_hours = total_duration_sec / 3600.0
    ember_spend = float(ember_row["total_cost_usd"])
    cost_per_hour = (ember_spend / indexed_hours) if indexed_hours > 0 else 0.0

    return {
        "model_mode": settings.model_mode,
        "active_model": (
            settings.meta_model
            if settings.model_mode == "ember"
            else settings.local_model
            if settings.model_mode == "local"
            else "mock-local"
        ),
        "ember_spend_usd": round(ember_spend, 6),
        "hard_cap_usd": settings.hard_budget_cap_usd,
        "hackathon_limit_usd": settings.hackathon_budget_limit_usd,
        "budget_remaining_usd": round(
            max(0.0, settings.hard_budget_cap_usd - ember_spend), 6
        ),
        "ember_calls": int(ember_row["total_calls"]),
        "total_calls": int(all_row["total_calls"]),
        "total_input_tokens": int(ember_row["total_input_tokens"]),
        "total_cached_tokens": int(ember_row["total_cached_tokens"]),
        "total_output_tokens": int(ember_row["total_output_tokens"]),
        "total_videos": int(media_row["total_videos"]),
        "total_clips": int(media_row["total_clips"]),
        "total_frames": int(frame_row["total_frames"]),
        "total_entities": int(entity_row["total_entities"]),
        "total_refinements": int(refinement_row["total_refinements"]),
        "indexed_duration_sec": round(total_duration_sec, 2),
        "indexed_hours": round(indexed_hours, 4),
        "cost_per_hour_usd": round(cost_per_hour, 4),
        "recent_calls": [dict(r) for r in recent_calls],
    }


def upsert_video(
    *,
    video_id: str,
    filename: str,
    source_path: str,
    duration_sec: float,
    width: int = 0,
    height: int = 0,
    media_type: str = "video",
    recorded_at: str | None = None,
    gps_json: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO videos (
                video_id, filename, source_path, duration_sec, width, height,
                media_type, recorded_at, gps_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                filename = excluded.filename,
                source_path = excluded.source_path,
                duration_sec = excluded.duration_sec,
                width = excluded.width,
                height = excluded.height,
                media_type = excluded.media_type,
                recorded_at = excluded.recorded_at,
                gps_json = excluded.gps_json
            """,
            (
                video_id,
                filename,
                source_path,
                float(duration_sec),
                int(width),
                int(height),
                media_type,
                recorded_at,
                gps_json,
                _utc_now(),
            ),
        )


def upsert_clip(
    *,
    clip_id: str,
    video_id: str,
    clip_index: int,
    start_sec: float,
    end_sec: float,
    mp4_path: str,
    thumbnail_path: str | None,
    summary: str,
    ocr_text: str,
    spoken_quotes: str,
    audio_cues: str,
    context_tag: str,
    lat: float | None = None,
    lon: float | None = None,
    location_note: str | None = None,
    raw_json: dict[str, Any] | None = None,
    indexed_by: str = "unknown",
    db_path: Path | str | None = None,
) -> None:
    duration_sec = max(0.0, float(end_sec) - float(start_sec))
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO clips (
                clip_id, video_id, clip_index, start_sec, end_sec, duration_sec,
                mp4_path, thumbnail_path, summary, ocr_text, spoken_quotes,
                audio_cues, context_tag, lat, lon, location_note, raw_json,
                indexed_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                summary = excluded.summary,
                ocr_text = excluded.ocr_text,
                spoken_quotes = excluded.spoken_quotes,
                audio_cues = excluded.audio_cues,
                context_tag = excluded.context_tag,
                thumbnail_path = excluded.thumbnail_path,
                lat = excluded.lat,
                lon = excluded.lon,
                location_note = excluded.location_note,
                raw_json = excluded.raw_json,
                indexed_by = excluded.indexed_by
            """,
            (
                clip_id,
                video_id,
                int(clip_index),
                float(start_sec),
                float(end_sec),
                duration_sec,
                mp4_path,
                thumbnail_path,
                summary or "",
                ocr_text or "",
                spoken_quotes or "",
                audio_cues or "",
                context_tag or "",
                lat,
                lon,
                location_note,
                json.dumps(raw_json) if raw_json is not None else None,
                indexed_by,
                _utc_now(),
            ),
        )
        # Keep FTS5 in sync
        conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (clip_id,))
        row = conn.execute(
            "SELECT refined_facts FROM clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        refined = row["refined_facts"] if row else ""
        conn.execute(
            """
            INSERT INTO clips_fts (
                clip_id, summary, ocr_text, spoken_quotes, audio_cues, context_tag, refined_facts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clip_id,
                summary or "",
                ocr_text or "",
                spoken_quotes or "",
                audio_cues or "",
                context_tag or "",
                refined or "",
            ),
        )


def upsert_entities(
    clip_id: str,
    entities: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> list[str]:
    """Normalize and link entities to a clip."""
    linked_ids: list[str] = []
    if not entities:
        return linked_ids
    with get_conn(db_path) as conn:
        for ent in entities:
            name = str(ent.get("name", "")).strip()
            if not name:
                continue
            canonical = " ".join(name.lower().split())
            etype = str(ent.get("type", "other")).strip().lower() or "other"
            row = conn.execute(
                "SELECT entity_id FROM entities WHERE canonical_name = ? AND entity_type = ?",
                (canonical, etype),
            ).fetchone()
            if row:
                entity_id = row["entity_id"]
            else:
                entity_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type) VALUES (?, ?, ?)",
                    (entity_id, canonical, etype),
                )
            conn.execute(
                "INSERT OR IGNORE INTO clip_entities (clip_id, entity_id) VALUES (?, ?)",
                (clip_id, entity_id),
            )
            linked_ids.append(entity_id)
    return linked_ids


def insert_clip_text_embedding(
    clip_id: str,
    model_name: str,
    vector: np.ndarray,
    db_path: Path | str | None = None,
) -> None:
    arr = np.asarray(vector, dtype=np.float32).ravel()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO clip_text_embeddings (clip_id, model_name, dim, vector_blob)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                model_name = excluded.model_name,
                dim = excluded.dim,
                vector_blob = excluded.vector_blob
            """,
            (clip_id, model_name, int(arr.shape[0]), vec_to_blob(arr)),
        )


def insert_frame_embeddings(
    rows: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> None:
    if not rows:
        return
    with get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO frame_embeddings (
                frame_id, clip_id, timestamp_sec, frame_path, phash, model_name, dim, vector_blob
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["frame_id"],
                    r["clip_id"],
                    float(r["timestamp_sec"]),
                    r["frame_path"],
                    r.get("phash", ""),
                    r["model_name"],
                    int(np.asarray(r["vector"]).ravel().shape[0]),
                    vec_to_blob(r["vector"]),
                )
                for r in rows
            ],
        )


def add_memory_refinement(
    *,
    clip_id: str,
    refined_facts: str,
    extracted_entities: list[dict[str, Any]] | None = None,
    source_query: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """VTree write-back cache: persist fine details from inspect_moment into SQLite & FTS5."""
    refinement_id = str(uuid.uuid4())
    with get_conn(db_path) as conn:
        clip = conn.execute(
            "SELECT summary, ocr_text, spoken_quotes, audio_cues, context_tag, refined_facts FROM clips WHERE clip_id = ?",
            (clip_id,),
        ).fetchone()
        if not clip:
            raise ValueError(f"Clip not found: {clip_id}")

        conn.execute(
            """
            INSERT INTO memory_refinements (refinement_id, clip_id, refined_facts, source_query, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (refinement_id, clip_id, refined_facts, source_query, _utc_now()),
        )

        existing = (clip["refined_facts"] or "").strip()
        combined = f"{existing}\n{refined_facts}".strip() if existing else refined_facts.strip()

        conn.execute(
            "UPDATE clips SET refined_facts = ? WHERE clip_id = ?",
            (combined, clip_id),
        )
        conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (clip_id,))
        conn.execute(
            """
            INSERT INTO clips_fts (
                clip_id, summary, ocr_text, spoken_quotes, audio_cues, context_tag, refined_facts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clip_id,
                clip["summary"],
                clip["ocr_text"],
                clip["spoken_quotes"],
                clip["audio_cues"],
                clip["context_tag"],
                combined,
            ),
        )

    linked = []
    if extracted_entities:
        linked = upsert_entities(clip_id, extracted_entities, db_path=db_path)

    return {
        "refinement_id": refinement_id,
        "clip_id": clip_id,
        "entities_linked": len(linked),
        "status": "saved",
    }


def upsert_open_loops(
    *,
    clip_id: str,
    video_id: str,
    timestamp_sec: float,
    loops: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """Persist proactively extracted open loops, object states, prices, or visual sightings."""
    if not loops:
        return 0
    saved = 0
    with get_conn(db_path) as conn:
        for item in loops:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            loop_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO open_loops (
                    loop_id, clip_id, video_id, loop_type, title, detail,
                    object_name, last_seen_location, timestamp_sec, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    loop_id,
                    clip_id,
                    video_id,
                    str(item.get("type", "reminder")).strip().lower() or "reminder",
                    title[:160],
                    str(item.get("detail", "")).strip()[:400],
                    str(item.get("object_name", "")).strip()[:80],
                    str(item.get("location", "")).strip()[:120],
                    float(item.get("timestamp_sec", timestamp_sec) or timestamp_sec),
                    _utc_now(),
                ),
            )
            saved += 1
    return saved


def list_open_loops(
    status: str | None = "open",
    limit: int = 30,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if status:
            rows = conn.execute(
                """
                SELECT o.*, v.filename, c.start_sec, c.end_sec, c.context_tag, c.thumbnail_path
                FROM open_loops o
                JOIN videos v ON v.video_id = o.video_id
                JOIN clips c ON c.clip_id = o.clip_id
                WHERE o.status = ?
                ORDER BY o.created_at DESC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT o.*, v.filename, c.start_sec, c.end_sec, c.context_tag, c.thumbnail_path
                FROM open_loops o
                JOIN videos v ON v.video_id = o.video_id
                JOIN clips c ON c.clip_id = o.clip_id
                ORDER BY o.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def resolve_open_loop(loop_id: str, db_path: Path | str | None = None) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "UPDATE open_loops SET status = 'resolved' WHERE loop_id = ?", (loop_id,)
        )
        return cur.rowcount > 0

