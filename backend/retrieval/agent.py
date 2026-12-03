"""4-Tool Bounded Agentic Recall Loop (search_clips, search_entities, inspect_moment, update_memory)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.db import add_memory_refinement, get_conn
from backend.ingest.keyframes import extract_dedup_keyframes
from backend.ingest.segmenter import cut_video_chunk, extract_audio_wav
from backend.model_client import ModelClient
from backend.retrieval.actions import ClipHit, RecallResponse, TraceStep
from backend.retrieval.hybrid_search import hybrid_search_clips, search_entity_graph


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_clips",
            "description": (
                "Search indexed video/image memories using 3-way hybrid retrieval "
                "(FTS5 BM25 OCR/transcript lexical + Word/Char-3gram TF-IDF + Fuzzy Entity Graph & Classical HSV Keyframes)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language text query for OCR, spoken quotes, and summaries.",
                    },
                    "visual_query": {
                        "type": ["string", "null"],
                        "description": "Optional visual appearance/color cue for classical HSV keyframe timestamp matching (e.g. 'red food cart', 'night driving').",
                    },
                    "context_filter": {
                        "type": ["string", "null"],
                        "description": "Optional app or setting filter (e.g. 'Instagram', 'Park', 'Browser').",
                    },
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_entities",
            "description": (
                "Query the normalized entity graph across separate videos and days to find all clips "
                "mentioning specific products, foods, places, or topics (ideal for price/item comparisons)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of entity names to look up.",
                    }
                },
                "required": ["entity_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_moment",
            "description": (
                "Coarse-to-fine verification: re-watch the raw full-resolution MP4 sub-clip from cold storage "
                "to verify small OCR text, prices, recipe ingredients, or exact timestamps down to the second."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "start_sec": {"type": ["number", "null"]},
                    "end_sec": {"type": ["number", "null"]},
                    "question": {
                        "type": "string",
                        "description": "Specific visual/audio question to verify in this clip.",
                    },
                },
                "required": ["clip_id", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": (
                "VTree write-back cache: persist newly verified fine details from inspect_moment "
                "into SQLite + FTS5 so future queries resolve instantly without re-watching the video."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "refined_facts": {
                        "type": "string",
                        "description": "Concise verified facts (exact prices, ingredients, timestamps, names).",
                    },
                    "extracted_entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "type": {"type": "string"},
                            },
                            "required": ["name", "type"],
                        },
                    },
                },
                "required": ["clip_id", "refined_facts"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = """You are ClipMind, an agentic personal multimodal memory recall assistant.
You have 4 tools: search_clips, search_entities, inspect_moment, and update_memory.

Strategy:
1. Start with search_clips (supplying both query and a vivid visual_query when visual appearance matters).
2. For cross-clip comparisons (prices, products, places across recordings), also call search_entities.
3. If the indexed summary/OCR lacks exact fine details (tiny prices, full recipe steps, exact second), call inspect_moment on the top 1-2 candidate clips to re-watch the raw cold-store video.
4. Whenever inspect_moment uncovers new details, call update_memory to cache those facts for future queries.
5. Finish by returning ONLY a valid JSON object matching this exact structure:
{
  "answer": "Concise grounded answer referencing exact timestamps and observed facts",
  "clips": [
    {
      "video_id": "...",
      "clip_id": "...",
      "start_sec": 12.0,
      "end_sec": 28.0,
      "best_frame_ts": 15.0,
      "thumbnail_path": "...",
      "why_relevant": "Short reason"
    }
  ],
  "action_card": {
    // Choose ONE of:
    // 1. {"type": "recipe", "title": "...", "ingredients": [...], "steps": [...], "prep_note": "..."}
    // 2. {"type": "map_pin", "title": "...", "lat": 37.77, "lon": -122.41, "landmark_note": "...", "timestamp_sec": 14.0}
    // 3. {"type": "comparison_table", "title": "...", "columns": [...], "rows": [[...], [...]]}
    // 4. {"type": "moment_summary", "title": "...", "highlights": [...]}
  }
}
"""

INSPECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detailed_answer": {"type": "string"},
        "exact_start_sec": {"type": ["number", "null"]},
        "exact_end_sec": {"type": ["number", "null"]},
        "refined_facts": {"type": "string"},
        "extracted_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string"},
                },
                "required": ["name", "type"],
            },
        },
    },
    "required": ["detailed_answer", "refined_facts", "extracted_entities"],
}


def inspect_clip_moment(
    *,
    clip_id: str,
    question: str,
    start_sec: float | None = None,
    end_sec: float | None = None,
    model_client: ModelClient,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Re-watch raw full-res MP4 from cold_store/ (or sub-window) to verify fine details."""
    with get_conn(db_path) as conn:
        clip = conn.execute(
            "SELECT * FROM clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
    if not clip:
        return {"error": f"Clip {clip_id} not found", "trace_summary": "Clip not found"}

    clip_dict = dict(clip)
    mp4_path = Path(clip_dict["mp4_path"])
    if not mp4_path.exists():
        return {
            "error": f"Cold-store file missing: {mp4_path}",
            "trace_summary": "Cold-store file missing",
        }

    clip_start = float(clip_dict["start_sec"])
    clip_end = float(clip_dict["end_sec"])
    is_image = mp4_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    with tempfile.TemporaryDirectory(prefix="clipmind_inspect_") as tmpdir:
        target_media = mp4_path
        sub_start_abs = clip_start

        if not is_image and start_sec is not None and end_sec is not None:
            rel_start = max(0.0, float(start_sec) - clip_start)
            rel_end = min(clip_end - clip_start, float(end_sec) - clip_start)
            if rel_end - rel_start >= 1.5 and (rel_start > 0.5 or rel_end < (clip_end - clip_start - 0.5)):
                sub_mp4 = Path(tmpdir) / "subclip.mp4"
                cut_video_chunk(mp4_path, sub_mp4, rel_start, rel_end)
                target_media = sub_mp4
                sub_start_abs = clip_start + rel_start

        # Extract high-res keyframes for local mode (or image fallback)
        kf_list = extract_dedup_keyframes(
            target_media,
            f"{clip_id}_inspect",
            clip_start_sec=sub_start_abs,
            interval_sec=1.5,
            phash_threshold=4,
            keyframes_dir=Path(tmpdir),
        )
        kf_pairs = [(kf.timestamp_sec, kf.frame_path) for kf in kf_list]

        audio_path = None
        if not is_image and model_client.mode == "local":
            wav = extract_audio_wav(target_media, Path(tmpdir) / "audio.wav")
            if wav:
                audio_path = str(wav)

        prompt = (
            f"Re-watch this high-resolution clip (global timestamp {clip_start:.1f}s–{clip_end:.1f}s) "
            f"carefully to answer the user's specific verification question:\n"
            f"Question: {question}\n"
            f"Extract exact OCR text, numbers, prices, ingredients, steps, and exact timestamps."
        )
        res = model_client.analyze_clip(
            mp4_path=str(target_media) if not is_image else None,
            keyframes=kf_pairs,
            audio_path=audio_path,
            prompt=prompt,
            json_schema=INSPECT_SCHEMA,
            effort="medium",
            prompt_type="inspect_moment",
            clip_id=clip_id,
        )

    res["clip_id"] = clip_id
    res["trace_summary"] = (
        f"Re-watched {clip_id} ({clip_start:.1f}s–{clip_end:.1f}s): "
        f"{str(res.get('refined_facts', res.get('detailed_answer', '')))[:100]}"
    )
    return res


def run_recall(
    query: str,
    *,
    model_client: ModelClient | None = None,
    db_path: Path | str | None = None,
    max_steps: int = 4,
    enable_inspect: bool = True,
) -> RecallResponse:
    """Execute the 4-tool agentic recall loop and return a grounded RecallResponse."""
    settings = get_settings()
    client = model_client or ModelClient(settings=settings, db_path=db_path)

    def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "search_clips":
            hits = hybrid_search_clips(
                query=str(args.get("query") or query),
                visual_query=args.get("visual_query"),
                context_filter=args.get("context_filter"),
                top_k=int(args.get("top_k") or 8),
                db_path=db_path,
            )
            return {
                "results": hits,
                "trace_summary": f"3-way RRF returned {len(hits)} clip(s)"
                + (
                    f" (top: {hits[0]['clip_id']} @ {hits[0]['start_sec']:.1f}s, score={hits[0]['rrf_score']:.4f})"
                    if hits
                    else ""
                ),
            }

        if name == "search_entities":
            names = args.get("entity_names") or []
            hits = search_entity_graph(names, db_path=db_path)
            return {
                "results": hits,
                "trace_summary": f"Entity graph matched {len(hits)} clip(s) for {names}",
            }

        if name == "inspect_moment":
            if not enable_inspect:
                return {
                    "detailed_answer": "inspect_moment disabled for ablation",
                    "refined_facts": "",
                    "extracted_entities": [],
                    "trace_summary": "Skipped inspect_moment (disabled)",
                }
            return inspect_clip_moment(
                clip_id=str(args["clip_id"]),
                question=str(args.get("question") or query),
                start_sec=args.get("start_sec"),
                end_sec=args.get("end_sec"),
                model_client=client,
                db_path=db_path,
            )

        if name == "update_memory":
            res = add_memory_refinement(
                clip_id=str(args["clip_id"]),
                refined_facts=str(args.get("refined_facts") or ""),
                extracted_entities=args.get("extracted_entities") or [],
                source_query=query,
                db_path=db_path,
            )
            res["trace_summary"] = (
                f"VTree write-back cached facts for {args['clip_id']} "
                f"(+{res['entities_linked']} entities)"
            )
            return res

        return {"error": f"Unknown tool: {name}", "trace_summary": f"Unknown tool {name}"}

    raw = client.run_recall_agent(
        user_query=query,
        tools=AGENT_TOOLS,
        tool_executor=_execute_tool,
        system_prompt=AGENT_SYSTEM_PROMPT,
        max_steps=max_steps,
        effort="medium",
    )

    # Enrich returned clips from SQLite so UI always has valid metadata
    raw_clips = raw.get("clips") or []
    clip_ids = [c["clip_id"] for c in raw_clips if isinstance(c, dict) and c.get("clip_id")]
    meta_by_id: dict[str, dict[str, Any]] = {}
    if clip_ids:
        placeholders = ",".join("?" for _ in clip_ids)
        with get_conn(db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, v.filename, v.media_type
                FROM clips c
                JOIN videos v ON v.video_id = c.video_id
                WHERE c.clip_id IN ({placeholders})
                """,
                clip_ids,
            ).fetchall()
        meta_by_id = {r["clip_id"]: dict(r) for r in rows}

    clips_out: list[ClipHit] = []
    for c in raw_clips:
        if not isinstance(c, dict) or not c.get("clip_id"):
            continue
        db_row = meta_by_id.get(c["clip_id"], {})
        clips_out.append(
            ClipHit(
                video_id=c.get("video_id") or db_row.get("video_id", ""),
                clip_id=c["clip_id"],
                filename=db_row.get("filename", ""),
                media_type=db_row.get("media_type", "video"),
                start_sec=float(c.get("start_sec", db_row.get("start_sec", 0.0))),
                end_sec=float(c.get("end_sec", db_row.get("end_sec", 0.0))),
                best_frame_ts=(
                    float(c["best_frame_ts"])
                    if c.get("best_frame_ts") is not None
                    else float(db_row.get("start_sec", 0.0))
                ),
                thumbnail_path=c.get("thumbnail_path") or db_row.get("thumbnail_path"),
                why_relevant=str(c.get("why_relevant", "")),
                score=float(c.get("score", 0.0)),
                context_tag=db_row.get("context_tag", ""),
                lat=db_row.get("lat"),
                lon=db_row.get("lon"),
            )
        )

    trace_out = [
        TraceStep(
            step=int(t.get("step", idx + 1)),
            tool=str(t.get("tool", "")),
            args=t.get("args") or {},
            latency_ms=int(t.get("latency_ms", 0)),
            summary=str(t.get("summary", "")),
        )
        for idx, t in enumerate(raw.get("trace") or [])
    ]

    return RecallResponse(
        query=query,
        answer=str(raw.get("answer", "")),
        clips=clips_out,
        action_card=raw.get("action_card") or {},
        trace=trace_out,
        query_cost_usd=float(raw.get("query_cost_usd", 0.0)),
        query_tokens=raw.get("query_tokens") or {"input": 0, "output": 0},
    )
