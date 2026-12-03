"""On-the-Fly FFmpeg Evidence Supercut Compiler: stitch multi-clip search hits into one answer MP4."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from backend.config import DATA_DIR, get_ffmpeg_bin
from backend.db import get_conn


SUPERCUTS_DIR = DATA_DIR / "supercuts"


def compile_evidence_supercut(
    clips: list[dict[str, Any]],
    *,
    max_clip_sec: float = 5.0,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Cut tight highlight windows around each matched clip and stitch them into one MP4."""
    if not clips:
        raise ValueError("No clips provided for supercut compilation.")

    SUPERCUTS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()

    # Resolve cold-store MP4 paths from SQLite
    clip_ids = [c["clip_id"] for c in clips[:5] if c.get("clip_id")]
    if not clip_ids:
        raise ValueError("No valid clip_ids provided.")

    placeholders = ",".join("?" for _ in clip_ids)
    with get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.clip_id, c.mp4_path, c.start_sec, c.end_sec, c.duration_sec,
                   c.context_tag, v.filename, v.media_type
            FROM clips c
            JOIN videos v ON v.video_id = c.video_id
            WHERE c.clip_id IN ({placeholders})
            """,
            clip_ids,
        ).fetchall()
    by_id = {r["clip_id"]: dict(r) for r in rows}

    valid_specs: list[dict[str, Any]] = []
    for c in clips[:5]:
        cid = c.get("clip_id")
        db_row = by_id.get(cid)
        if not db_row or db_row["media_type"] != "video":
            continue
        p = Path(db_row["mp4_path"])
        if not p.exists():
            continue

        # Compute local highlight window centered near best_frame_ts
        clip_dur = max(1.0, float(db_row["duration_sec"] or (db_row["end_sec"] - db_row["start_sec"])))
        seg_len = min(max_clip_sec, clip_dur)
        best_abs = c.get("best_frame_ts")
        if best_abs is not None:
            rel_center = max(0.0, float(best_abs) - float(db_row["start_sec"]))
            rel_start = max(0.0, min(clip_dur - seg_len, rel_center - seg_len * 0.4))
        else:
            rel_start = 0.0

        valid_specs.append(
            {
                "clip_id": cid,
                "mp4_path": str(p),
                "filename": db_row["filename"],
                "context_tag": db_row["context_tag"],
                "rel_start": round(rel_start, 2),
                "duration": round(seg_len, 2),
                "global_start": round(float(db_row["start_sec"]) + rel_start, 1),
                "global_end": round(float(db_row["start_sec"]) + rel_start + seg_len, 1),
            }
        )

    if not valid_specs:
        raise ValueError("No video clips available on disk to compile supercut.")

    sig = hashlib.sha1(
        "|".join(f"{s['clip_id']}:{s['rel_start']}:{s['duration']}" for s in valid_specs).encode()
    ).hexdigest()[:12]
    out_mp4 = SUPERCUTS_DIR / f"supercut_{sig}.mp4"

    if not out_mp4.exists():
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        filter_parts: list[str] = []
        concat_inputs: list[str] = []

        for idx, spec in enumerate(valid_specs):
            cmd += [
                "-ss",
                f"{spec['rel_start']:.2f}",
                "-t",
                f"{spec['duration']:.2f}",
                "-i",
                spec["mp4_path"],
            ]
            filter_parts.append(
                f"[{idx}:v]scale=854:480:force_original_aspect_ratio=decrease,"
                f"pad=854:480:(ow-iw)/2:(oh-ih)/2:color=0x09090b,fps=24,setsar=1[v{idx}]"
            )
            concat_inputs.append(f"[v{idx}]")

        n = len(valid_specs)
        filter_complex = ";".join(filter_parts) + ";" + "".join(concat_inputs) + f"concat=n={n}:v=1:a=0[vout]"
        cmd += [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    # Build chapter markers for the stitched supercut timeline
    chapters: list[dict[str, Any]] = []
    cursor = 0.0
    for s in valid_specs:
        chapters.append(
            {
                "clip_id": s["clip_id"],
                "filename": s["filename"],
                "context_tag": s["context_tag"],
                "supercut_start": round(cursor, 2),
                "supercut_end": round(cursor + s["duration"], 2),
                "source_range": f"{s['global_start']:.1f}s–{s['global_end']:.1f}s",
            }
        )
        cursor += s["duration"]

    return {
        "supercut_id": sig,
        "url": f"/api/media/supercut/{sig}",
        "total_duration_sec": round(cursor, 2),
        "clip_count": len(valid_specs),
        "chapters": chapters,
    }
