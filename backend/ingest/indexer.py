"""Dual-Channel Multimodal Ingestion Orchestrator (Channel 1: Muse Ember 1.0 JSON + Channel 2: Classical Keyframe Index)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import uuid
from pathlib import Path
from typing import Any, Callable

from backend.config import get_settings
from backend.db import (
    init_db,
    insert_clip_text_embedding,
    insert_frame_embeddings,
    upsert_clip,
    upsert_entities,
    upsert_open_loops,
    upsert_video,
)
from backend.ingest.keyframes import extract_dedup_keyframes, get_embedding_engine
from backend.ingest.segmenter import segment_media
from backend.model_client import ModelClient


CLIP_INDEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "2-3 sentence dense description of visual action, UI context, and topic",
        },
        "ocr_text": {
            "type": "string",
            "description": "All visible on-screen text, handles, titles, prices, ingredients, signs",
        },
        "spoken_quotes": {
            "type": "string",
            "description": "Key spoken phrases or recipe/factual statements",
        },
        "audio_cues": {
            "type": "string",
            "description": "Non-speech sounds (music, street cart jingle, traffic, notifications)",
        },
        "context_tag": {
            "type": "string",
            "description": "App name (e.g. Instagram, Browser) OR physical setting (e.g. Park, Cafe, Kitchen)",
        },
        "entities": {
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
        "open_loops": {
            "type": "array",
            "description": "Proactive memory items: spoken promises, notable objects & where they were seen, prices/deals, signs, playlists, or reminders.",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["object_state", "promise", "price_deal", "location_pin", "reminder"],
                    },
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "object_name": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["type", "title", "detail"],
            },
        },
    },
    "required": [
        "summary",
        "ocr_text",
        "spoken_quotes",
        "audio_cues",
        "context_tag",
        "entities",
        "open_loops",
    ],
}

CLIP_INDEX_PROMPT = (
    "You are ClipMind's multimodal personal memory OS indexer. Watch this video clip (including its audio) "
    "carefully and extract a richly detailed structured episodic memory record.\n"
    "Be thorough and exact about:\n"
    "- Exact dish, recipe, or activity identification: distinguish specific foods and techniques (e.g., croissants / laminated pastry dough vs. pizza dough vs. bread rolls), count exact repetitions (e.g., how many times dough is folded/rolled, sets/reps, steps), temperatures, times, and ingredient measurements.\n"
    "- Visible on-screen text (OCR): titles, prices, ingredients, brand names, playlists, handles, street signs, store names, slide numbers, dates.\n"
    "- Spoken quotes: key facts, promises, recipe steps, exact numbers, names, and instructions.\n"
    "- Visual objects and background details even if unspoken (e.g. a yellow sports car, street cart, gym equipment, tools, landmarks, clothing).\n"
    "- Audio cues: music genre/language (e.g. Arabic/Middle Eastern song, lo-fi, upbeat pop), jingles, ambient setting.\n"
    "- Normalized entities (food, recipe, ingredient, product, place, app, person, brand, vehicle, topic).\n"
    "- Proactive open_loops (1-3 items max): notable object locations/states, spoken promises, price deals, playlists, or memorable visual sightings worth remembering automatically."
)


def ingest_media(
    source_path: str | Path,
    *,
    filename: str | None = None,
    video_id: str | None = None,
    gps_sidecar_path: str | Path | None = None,
    model_client: ModelClient | None = None,
    db_path: Path | str | None = None,
    strategy: str | None = None,
    phash_threshold: int | None = None,
    index_video_height: int | None = None,
    index_video_fps: int | None = None,
    effort: str = "low",
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> dict[str, Any]:
    """Run full Dual-Channel ingestion on a video or image file."""
    settings = get_settings()
    init_db(db_path)

    src = Path(source_path)
    vid = video_id or f"vid_{uuid.uuid4().hex[:10]}"
    fname = filename or src.name
    client = model_client or ModelClient(settings=settings, db_path=db_path)
    embedder = get_embedding_engine()

    def _emit(stage: str, pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(stage, pct, msg)

    _emit("segmenting", 0.1, f"Probing and segmenting {fname}...")
    seg_strategy = strategy or settings.segment_strategy
    use_audio = client.mode == "local" and settings.local_audio_mode != "none"

    info, segments, gps_points = segment_media(
        src,
        vid,
        strategy=seg_strategy,
        min_sec=settings.segment_min_sec,
        max_sec=settings.segment_max_sec,
        fixed_sec=settings.segment_fixed_sec,
        overlap_sec=settings.segment_overlap_sec,
        index_video_height=(
            index_video_height
            if index_video_height is not None
            else settings.index_video_height
        ),
        index_video_fps=(
            index_video_fps
            if index_video_fps is not None
            else settings.index_video_fps
        ),
        extract_audio=use_audio,
        gps_sidecar_path=gps_sidecar_path,
    )

    upsert_video(
        video_id=vid,
        filename=fname,
        source_path=str(src),
        duration_sec=info.duration_sec,
        width=info.width,
        height=info.height,
        media_type=info.media_type,
        gps_json=json.dumps(gps_points) if gps_points else None,
        db_path=db_path,
    )

    total_clips = len(segments)
    total_frames = 0
    total_entities = 0
    total_cost_usd = 0.0
    indexed_clips: list[dict[str, Any]] = []

    p_thresh = (
        phash_threshold if phash_threshold is not None else settings.phash_threshold
    )

    # --------------------------------------------------------------
    # Stage A: Channel 2 Per-Keyframe Visual Index ($0 Local MPS)
    # --------------------------------------------------------------
    prepared: list[tuple[int, Any, str, list[Any], list[Any]]] = []
    for idx, seg in enumerate(segments):
        clip_id = f"{vid}_c{seg.clip_index:03d}"
        _emit(
            "keyframes",
            0.12 + 0.28 * (idx / max(1, total_clips)),
            f"Extracting & indexing keyframes for clip {idx + 1}/{total_clips}...",
        )
        kf_list = extract_dedup_keyframes(
            seg.mp4_path,
            clip_id,
            clip_start_sec=seg.start_sec,
            interval_sec=settings.keyframe_interval_sec,
            phash_threshold=p_thresh,
        )
        frame_vecs = (
            embedder.encode_images([kf.frame_path for kf in kf_list])
            if kf_list
            else []
        )
        prepared.append((idx, seg, clip_id, kf_list, frame_vecs))

    # --------------------------------------------------------------
    # Stage B: Channel 1 Native Multimodal Extraction (Concurrent on Ember)
    # --------------------------------------------------------------
    def _run_extract(item: tuple[int, Any, str, list[Any], list[Any]]) -> dict[str, Any]:
        idx, seg, clip_id, kf_list, _ = item
        analysis_mp4 = seg.index_mp4_path or seg.mp4_path
        kf_pairs = [(kf.timestamp_sec, kf.frame_path) for kf in kf_list]
        return client.analyze_clip(
            mp4_path=analysis_mp4,
            keyframes=kf_pairs,
            audio_path=seg.audio_path,
            prompt=f"{CLIP_INDEX_PROMPT}\nSource filename: {fname}",
            json_schema=CLIP_INDEX_SCHEMA,
            effort=effort,
            prompt_type="index_clip",
            clip_id=clip_id,
        )

    _emit(
        "indexing",
        0.42,
        f"Indexing {total_clips} clips concurrently with {client.mode}...",
    )
    if client.mode == "ember" and total_clips > 1:
        max_workers = min(8, total_clips)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            extracted_list = list(pool.map(_run_extract, prepared))
    else:
        extracted_list = [_run_extract(item) for item in prepared]

    # --------------------------------------------------------------
    # Stage C: Persist SQLite + Algorithmic Text Descriptors + Entity Graph
    # --------------------------------------------------------------
    for (idx, seg, clip_id, kf_list, frame_vecs), extracted in zip(prepared, extracted_list):
        thumb_path = kf_list[0].frame_path if kf_list else None
        meta = extracted.get("_meta", {})
        total_cost_usd += float(meta.get("cost_usd", 0.0))

        summary = str(extracted.get("summary", "")).strip()
        if not summary and extracted.get("raw_text"):
            summary = str(extracted["raw_text"]).strip()[:500]
        ocr_text = str(extracted.get("ocr_text", "")).strip()
        spoken_quotes = str(extracted.get("spoken_quotes", "")).strip()
        audio_cues = str(extracted.get("audio_cues", "")).strip()
        context_tag = str(extracted.get("context_tag", "")).strip() or "Recording"
        entities = extracted.get("entities") or []
        if not isinstance(entities, list):
            entities = []

        upsert_clip(
            clip_id=clip_id,
            video_id=vid,
            clip_index=seg.clip_index,
            start_sec=seg.start_sec,
            end_sec=seg.end_sec,
            mp4_path=seg.mp4_path,
            thumbnail_path=thumb_path,
            summary=summary,
            ocr_text=ocr_text,
            spoken_quotes=spoken_quotes,
            audio_cues=audio_cues,
            context_tag=context_tag,
            lat=seg.lat,
            lon=seg.lon,
            location_note=seg.location_note,
            raw_json=extracted,
            indexed_by=f"{meta.get('provider', client.mode)}:{meta.get('model', '')}",
            db_path=db_path,
        )

        # Persist frame embeddings AFTER clip row exists (foreign key)
        if kf_list:
            frame_rows = [
                {
                    "frame_id": kf.frame_id,
                    "clip_id": clip_id,
                    "timestamp_sec": kf.timestamp_sec,
                    "frame_path": kf.frame_path,
                    "phash": kf.phash,
                    "model_name": settings.visual_embed_model,
                    "vector": frame_vecs[i],
                }
                for i, kf in enumerate(kf_list)
            ]
            insert_frame_embeddings(frame_rows, db_path=db_path)
            total_frames += len(frame_rows)

        # Persist clip algorithmic text descriptor (384-D word+char3gram hash)
        combined_text = " | ".join(
            part
            for part in (
                context_tag,
                summary,
                ocr_text,
                spoken_quotes,
                audio_cues,
            )
            if part
        )
        text_vec = embedder.encode_text([combined_text])[0]
        insert_clip_text_embedding(
            clip_id=clip_id,
            model_name=settings.text_embed_model,
            vector=text_vec,
            db_path=db_path,
        )

        # Persist normalized entity graph
        linked = upsert_entities(clip_id, entities, db_path=db_path)
        total_entities += len(linked)

        # Persist proactive open loops / object states (zero extra API cost)
        open_loops = extracted.get("open_loops") or []
        if isinstance(open_loops, list) and open_loops:
            upsert_open_loops(
                clip_id=clip_id,
                video_id=vid,
                timestamp_sec=seg.start_sec,
                loops=open_loops,
                db_path=db_path,
            )

        indexed_clips.append(
            {
                "clip_id": clip_id,
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "frames": len(kf_list),
                "context_tag": context_tag,
                "summary": summary,
            }
        )

    _emit("complete", 1.0, f"Indexed {total_clips} clips ({total_frames} keyframes).")
    return {
        "video_id": vid,
        "filename": fname,
        "media_type": info.media_type,
        "duration_sec": round(info.duration_sec, 2),
        "clips_indexed": total_clips,
        "frames_indexed": total_frames,
        "entities_linked": total_entities,
        "cost_usd": round(total_cost_usd, 6),
        "clips": indexed_clips,
    }
