"""ClipMind FastAPI backend: ingest, 4-tool agentic recall, range-streaming media, and live cost ledger."""

from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.config import UPLOADS_DIR, get_settings
from backend.db import (
    get_conn,
    get_cost_stats,
    init_db,
    list_open_loops,
    resolve_open_loop,
    upsert_open_loops,
)
from backend.ingest.indexer import ingest_media
from backend.model_client import BudgetExceededError
from backend.retrieval.agent import run_recall
from backend.retrieval.look_recall import look_and_recall
from backend.retrieval.supercut import SUPERCUTS_DIR, compile_evidence_supercut


app = FastAPI(title="ClipMind API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job tracker for real-time ingest drawer progress
_INGEST_JOBS: dict[str, dict[str, Any]] = {}


@app.on_event("startup")
def _startup() -> None:
    settings = get_settings()
    settings.ensure_dirs()
    init_db()

    # Pre-warm classical descriptor engine in background so first search has zero cold-start delay
    def _warmup() -> None:
        try:
            from backend.ingest.keyframes import get_embedding_engine

            eng = get_embedding_engine()
            eng.encode_text(["warmup"])
            eng.encode_visual_query("warmup")
        except Exception:
            pass

    threading.Thread(target=_warmup, daemon=True).start()


class SearchRequest(BaseModel):
    query: str
    max_steps: int = 4
    enable_inspect: bool = True


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "model_mode": settings.model_mode,
        "hard_cap_usd": settings.hard_budget_cap_usd,
    }


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    return get_cost_stats()


@app.get("/api/stats/export")
def export_usage_trace() -> JSONResponse:
    """Export complete Ember API usage ledger & unit economics for hackathon Proof of Usage."""
    data = get_cost_stats()
    with get_conn() as conn:
        all_calls = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cost_ledger ORDER BY timestamp ASC"
            ).fetchall()
        ]
    data["all_calls"] = all_calls
    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": 'attachment; filename="clipmind_usage_trace.json"'
        },
    )


@app.get("/api/videos")
def list_videos() -> dict[str, Any]:
    with get_conn() as conn:
        videos = [
            dict(r)
            for r in conn.execute(
                """
                SELECT v.*, COUNT(c.clip_id) AS clip_count
                FROM videos v
                LEFT JOIN clips c ON c.video_id = v.video_id
                GROUP BY v.video_id
                ORDER BY v.created_at DESC
                """
            ).fetchall()
        ]
        clips = [
            dict(r)
            for r in conn.execute(
                """
                SELECT clip_id, video_id, clip_index, start_sec, end_sec, duration_sec,
                       context_tag, summary, lat, lon, location_note, thumbnail_path
                FROM clips
                ORDER BY video_id, clip_index ASC
                """
            ).fetchall()
        ]
    return {"videos": videos, "clips": clips}


@app.get("/api/examples")
def example_queries() -> dict[str, Any]:
    """Generate dynamic Spotlight example queries from actually indexed videos/entities."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.clip_id, c.context_tag, c.summary, v.filename
            FROM clips c
            JOIN videos v ON v.video_id = c.video_id
            ORDER BY c.created_at DESC
            LIMIT 12
            """
        ).fetchall()

    examples: list[dict[str, str]] = []
    seen_tags: set[str] = set()
    for r in rows:
        tag = (r["context_tag"] or "Clip").strip()
        summary = (r["summary"] or "").strip()
        if not summary:
            continue
        key = f"{r['filename']}:{tag}"
        if key in seen_tags:
            continue
        seen_tags.add(key)
        short = summary.split(".")[0][:72].strip()
        examples.append(
            {
                "label": short,
                "query": f"Find the moment showing: {short}",
                "tag": tag[:14],
            }
        )
        if len(examples) >= 4:
            break

    return {"examples": examples}


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        clip_ids = [
            r["clip_id"]
            for r in conn.execute(
                "SELECT clip_id FROM clips WHERE video_id = ?", (video_id,)
            ).fetchall()
        ]
        for cid in clip_ids:
            conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (cid,))
        cur = conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Video not found")
    return {"deleted": video_id, "clips_removed": len(clip_ids)}


@app.post("/api/search")
def search_memory(req: SearchRequest) -> dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        res = run_recall(
            req.query.strip(),
            max_steps=req.max_steps,
            enable_inspect=req.enable_inspect,
        )
        return res.model_dump()
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/ingest")
async def upload_and_ingest(
    file: UploadFile = File(...),
    gps_sidecar: UploadFile | None = File(default=None),
    strategy: str | None = Form(default=None),
) -> dict[str, Any]:
    """Accept an MP4/image upload (+ optional GPS JSON/GPX sidecar) and ingest asynchronously."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest_path = UPLOADS_DIR / f"{job_id}_{safe_name}"
    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    gps_dest: Path | None = None
    if gps_sidecar and gps_sidecar.filename:
        gps_dest = UPLOADS_DIR / f"{job_id}_{Path(gps_sidecar.filename).name}"
        with open(gps_dest, "wb") as out:
            shutil.copyfileobj(gps_sidecar.file, out)

    _INGEST_JOBS[job_id] = {
        "job_id": job_id,
        "filename": safe_name,
        "stage": "queued",
        "progress": 0.0,
        "message": "Queued for dual-channel ingestion...",
        "result": None,
        "error": None,
    }

    def _run() -> None:
        def _cb(stage: str, pct: float, msg: str) -> None:
            _INGEST_JOBS[job_id].update(
                {"stage": stage, "progress": round(pct, 3), "message": msg}
            )

        try:
            res = ingest_media(
                dest_path,
                filename=safe_name,
                gps_sidecar_path=gps_dest,
                strategy=strategy,
                progress_callback=_cb,
            )
            _INGEST_JOBS[job_id].update(
                {
                    "stage": "complete",
                    "progress": 1.0,
                    "message": f"Indexed {res['clips_indexed']} clip(s) & {res['frames_indexed']} keyframes.",
                    "result": res,
                }
            )
        except Exception as exc:
            _INGEST_JOBS[job_id].update(
                {"stage": "error", "message": str(exc), "error": str(exc)}
            )

    threading.Thread(target=_run, daemon=True).start()
    return _INGEST_JOBS[job_id]


@app.get("/api/ingest/{job_id}")
def get_ingest_status(job_id: str) -> dict[str, Any]:
    job = _INGEST_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Ingest job not found")
    return job


@app.get("/api/media/video/{video_id}")
def stream_video(video_id: str) -> FileResponse:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT source_path, media_type FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video not found")
    path = Path(row["source_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file missing on disk")
    media_type = "video/mp4" if row["media_type"] == "video" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


@app.get("/api/media/clip/{clip_id}")
def stream_clip(clip_id: str) -> FileResponse:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT mp4_path FROM clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Clip not found")
    path = Path(row["mp4_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip file missing on disk")
    ext = path.suffix.lower()
    mime = "video/mp4" if ext in {".mp4", ".mov", ".m4v"} else "image/jpeg"
    return FileResponse(path, media_type=mime)


@app.get("/api/media/thumb/{clip_id}")
def get_clip_thumbnail(clip_id: str) -> FileResponse:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT thumbnail_path FROM clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
    if not row or not row["thumbnail_path"]:
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    path = Path(row["thumbnail_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail missing on disk")
    return FileResponse(path, media_type="image/jpeg")


# ------------------------------------------------------------------
# Proactive Memory / Spatial Open Loops
# ------------------------------------------------------------------
@app.get("/api/memory/proactive")
def get_proactive_memory() -> dict[str, Any]:
    loops = list_open_loops(status="open", limit=30)
    # Auto-seed proactive memory items from existing indexed clips if table is empty
    if not loops:
        with get_conn() as conn:
            clips = conn.execute(
                """
                SELECT c.clip_id, c.video_id, c.start_sec, c.context_tag,
                       c.summary, c.ocr_text, c.spoken_quotes, v.filename
                FROM clips c
                JOIN videos v ON v.video_id = c.video_id
                ORDER BY c.created_at DESC
                LIMIT 12
                """
            ).fetchall()
        for c in clips:
            derived = []
            ocr = (c["ocr_text"] or "").strip()
            summary = (c["summary"] or "").strip()
            if ocr:
                derived.append(
                    {
                        "type": "reminder",
                        "title": f"Captured on-screen text in {c['filename']}",
                        "detail": ocr[:240],
                        "object_name": c["context_tag"] or "Text",
                        "location": c["context_tag"] or "",
                    }
                )
            elif summary:
                derived.append(
                    {
                        "type": "object_state",
                        "title": f"{c['context_tag'] or 'Moment'} — {c['filename']}",
                        "detail": summary.split(".")[0][:220],
                        "object_name": c["context_tag"] or "Scene",
                        "location": c["context_tag"] or "",
                    }
                )
            if derived:
                upsert_open_loops(
                    clip_id=c["clip_id"],
                    video_id=c["video_id"],
                    timestamp_sec=float(c["start_sec"]),
                    loops=derived,
                )
        loops = list_open_loops(status="open", limit=30)

    return {"open_loops": loops, "count": len(loops)}


@app.post("/api/memory/proactive/{loop_id}/resolve")
def resolve_proactive_item(loop_id: str) -> dict[str, Any]:
    ok = resolve_open_loop(loop_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Open loop not found")
    return {"loop_id": loop_id, "status": "resolved"}


# ------------------------------------------------------------------
# Live 'Look & Recall' Glasses Mode (Camera Frame -> Memory Radar + HUD Whisper)
# ------------------------------------------------------------------
@app.post("/api/look")
async def look_recall_endpoint(
    frame: UploadFile = File(...),
    question: str = Form(default=""),
    deep_analyze: bool = Form(default=True),
) -> dict[str, Any]:
    img_bytes = await frame.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty camera frame")
    try:
        return look_and_recall(
            img_bytes,
            question=question.strip(),
            deep_analyze=deep_analyze,
        )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ------------------------------------------------------------------
# On-the-Fly FFmpeg Evidence Supercut Compiler
# ------------------------------------------------------------------
class SupercutRequest(BaseModel):
    clips: list[dict[str, Any]]
    max_clip_sec: float = 4.5


@app.post("/api/supercut")
def create_supercut(req: SupercutRequest) -> dict[str, Any]:
    try:
        return compile_evidence_supercut(req.clips, max_clip_sec=req.max_clip_sec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/media/supercut/{supercut_id}")
def stream_supercut(supercut_id: str) -> FileResponse:
    safe_id = "".join(ch for ch in supercut_id if ch.isalnum())
    path = SUPERCUTS_DIR / f"supercut_{safe_id}.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Supercut not found")
    return FileResponse(path, media_type="video/mp4")
