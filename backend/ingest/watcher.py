"""Local watch-folder auto-ingestor for ClipMind.

Watches one or more local directories (e.g., macOS Screen Recordings, synced Ray-Ban Meta
glasses media exports, or a Saved Reels folder) and automatically indexes new videos/images
plus matching .json/.gpx GPS sidecars without duplicating previously indexed files.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from backend.db import get_conn, init_db
from backend.ingest.indexer import ingest_media

SUPPORTED_MEDIA_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


def find_matching_gps_sidecar(media_path: Path) -> Path | None:
    """Look for a matching <stem>.json or <stem>.gpx sidecar in the same folder."""
    for ext in (".json", ".gpx"):
        candidate = media_path.with_suffix(ext)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _indexed_source_paths(db_path: Path | str | None = None) -> set[str]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT source_path FROM videos").fetchall()
        return {str(Path(r["source_path"]).resolve()) for r in rows if r["source_path"]}


def _is_file_stable(path: Path, settle_sec: float = 0.5) -> bool:
    """Ensure a file is no longer actively being written (e.g. active screen recording)."""
    if not path.exists():
        return False
    size1 = path.stat().st_size
    if size1 <= 0:
        return False
    if settle_sec > 0:
        time.sleep(settle_sec)
        if not path.exists():
            return False
        size2 = path.stat().st_size
        return size1 == size2
    return True


def scan_and_ingest_once(
    folders: list[Path],
    *,
    db_path: Path | str | None = None,
    settle_sec: float = 0.5,
    on_event: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Scan folders once and ingest any new supported media files not yet in SQLite."""
    init_db(db_path)
    already_indexed = _indexed_source_paths(db_path)
    results: list[dict[str, Any]] = []

    for folder in folders:
        if not folder.exists() or not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.name.startswith(".") or path.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
                continue
            resolved = str(path.resolve())
            if resolved in already_indexed:
                continue
            if not _is_file_stable(path, settle_sec=settle_sec):
                continue

            gps_path = find_matching_gps_sidecar(path)
            if on_event:
                gps_note = f" (+GPS {gps_path.name})" if gps_path else ""
                on_event(f"Auto-ingesting {path.name}{gps_note}...")

            res = ingest_media(
                path,
                filename=path.name,
                gps_sidecar_path=gps_path,
                db_path=db_path,
            )
            already_indexed.add(resolved)
            results.append(res)
            if on_event:
                on_event(
                    f"Indexed {path.name}: {res['clips_indexed']} clips, "
                    f"{res['frames_indexed']} frames (${res['cost_usd']:.5f})"
                )

    return results


def watch_folders(
    folders: list[Path],
    *,
    poll_interval_sec: float = 3.0,
    once: bool = False,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Continuously watch local folders and auto-ingest new media as it arrives."""
    resolved_folders = [f.expanduser().resolve() for f in folders]
    for f in resolved_folders:
        f.mkdir(parents=True, exist_ok=True)

    print(
        "ClipMind Watch-Folder Auto-Ingest active on:\n"
        + "\n".join(f"  - {f}" for f in resolved_folders),
        flush=True,
    )

    if once:
        return scan_and_ingest_once(
            resolved_folders,
            db_path=db_path,
            settle_sec=0.0,
            on_event=lambda msg: print(f"[watch] {msg}", flush=True),
        )

    all_results: list[dict[str, Any]] = []
    try:
        while True:
            batch = scan_and_ingest_once(
                resolved_folders,
                db_path=db_path,
                settle_sec=0.5,
                on_event=lambda msg: print(f"[watch] {msg}", flush=True),
            )
            all_results.extend(batch)
            time.sleep(poll_interval_sec)
    except KeyboardInterrupt:
        print("\n[watch] Stopped cleanly.", flush=True)
    return all_results
