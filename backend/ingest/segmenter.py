"""Video/image probing, ffmpeg scene-cut / fixed chunking, downscaling, and GPS sidecar parsing."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import av
from PIL import Image

from backend.config import COLD_STORE_DIR, get_ffmpeg_bin


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class MediaInfo:
    media_type: str  # "video" | "image"
    duration_sec: float
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass
class SegmentSpec:
    clip_index: int
    start_sec: float
    end_sec: float
    mp4_path: str
    index_mp4_path: str | None
    audio_path: str | None
    lat: float | None = None
    lon: float | None = None
    location_note: str | None = None


def probe_media(path: str | Path) -> MediaInfo:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        with Image.open(p) as img:
            w, h = img.size
        return MediaInfo(
            media_type="image",
            duration_sec=1.0,
            width=w,
            height=h,
            fps=1.0,
            has_audio=False,
        )

    with av.open(str(p)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        if not v_streams:
            raise ValueError(f"No video stream found in {p}")
        vs = v_streams[0]
        duration_sec = 0.0
        if container.duration is not None:
            duration_sec = float(container.duration) / av.time_base
        elif vs.duration is not None and vs.time_base is not None:
            duration_sec = float(vs.duration * vs.time_base)
        fps = float(vs.average_rate) if vs.average_rate else 30.0
        return MediaInfo(
            media_type="video",
            duration_sec=max(0.1, duration_sec),
            width=int(vs.width or 0),
            height=int(vs.height or 0),
            fps=fps,
            has_audio=len(a_streams) > 0,
        )


def parse_gps_sidecar(sidecar_path: str | Path | None) -> list[dict[str, Any]]:
    """Parse optional .json or .gpx location sidecar into sorted [{t, lat, lon, note}]."""
    if not sidecar_path:
        return []
    p = Path(sidecar_path)
    if not p.exists():
        return []

    ext = p.suffix.lower()
    points: list[dict[str, Any]] = []
    if ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "points" in data and isinstance(data["points"], list):
                raw_pts = data["points"]
            elif "lat" in data and "lon" in data:
                raw_pts = [data]
            else:
                raw_pts = []
        elif isinstance(data, list):
            raw_pts = data
        else:
            raw_pts = []

        for pt in raw_pts:
            if "lat" in pt and "lon" in pt:
                points.append(
                    {
                        "t": float(pt.get("t", pt.get("time_sec", pt.get("timestamp_sec", 0.0)))),
                        "lat": float(pt["lat"]),
                        "lon": float(pt["lon"]),
                        "note": str(pt.get("note", pt.get("landmark", ""))),
                    }
                )
    elif ext == ".gpx":
        tree = ET.parse(p)
        root = tree.getroot()
        t0: datetime | None = None
        for elem in root.iter():
            if elem.tag.endswith("trkpt") or elem.tag.endswith("wpt"):
                lat = float(elem.attrib["lat"])
                lon = float(elem.attrib["lon"])
                t_sec = 0.0
                note = ""
                for child in elem:
                    if child.tag.endswith("time") and child.text:
                        dt = datetime.fromisoformat(child.text.replace("Z", "+00:00"))
                        if t0 is None:
                            t0 = dt
                        t_sec = (dt - t0).total_seconds()
                    elif child.tag.endswith("name") and child.text:
                        note = child.text.strip()
                points.append({"t": t_sec, "lat": lat, "lon": lon, "note": note})

    points.sort(key=lambda x: x["t"])
    return points


def lookup_gps_for_window(
    points: list[dict[str, Any]], start_sec: float, end_sec: float
) -> tuple[float | None, float | None, str | None]:
    if not points:
        return None, None, None
    mid = 0.5 * (start_sec + end_sec)
    closest = min(points, key=lambda pt: abs(pt["t"] - mid))
    return closest["lat"], closest["lon"], closest.get("note") or None


def detect_scene_cuts(video_path: str | Path, threshold: float = 0.30) -> list[float]:
    """Use ffmpeg scene-change filter to find visual cut timestamps (seconds)."""
    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    cuts: list[float] = []
    for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr):
        cuts.append(float(match.group(1)))
    return sorted(set(cuts))


def compute_segment_windows(
    duration_sec: float,
    strategy: str = "scene",
    scene_cuts: list[float] | None = None,
    min_sec: float = 15.0,
    max_sec: float = 30.0,
    fixed_sec: float = 25.0,
    overlap_sec: float = 3.0,
) -> list[tuple[float, float]]:
    """Compute (start_sec, end_sec) clip windows."""
    if duration_sec <= max_sec:
        return [(0.0, round(duration_sec, 3))]

    windows: list[tuple[float, float]] = []
    if strategy == "fixed":
        step = max(5.0, fixed_sec - overlap_sec)
        cur = 0.0
        while cur < duration_sec:
            end = min(duration_sec, cur + fixed_sec)
            if end - cur < 2.0 and windows:
                break
            windows.append((round(cur, 3), round(end, 3)))
            if end >= duration_sec:
                break
            cur += step
        return windows

    # Scene-cut aligned greedy windowing within [min_sec, max_sec]
    cuts = sorted(c for c in (scene_cuts or []) if 0.0 < c < duration_sec)
    cur = 0.0
    while cur < duration_sec:
        remaining = duration_sec - cur
        if remaining <= max_sec:
            windows.append((round(cur, 3), round(duration_sec, 3)))
            break

        # Find scene cuts inside [cur + min_sec, cur + max_sec]
        candidates = [c for c in cuts if cur + min_sec <= c <= cur + max_sec]
        if candidates:
            # Prefer the cut closest to ~22s (middle of [15, 30])
            target = cur + 0.5 * (min_sec + max_sec)
            next_end = min(candidates, key=lambda c: abs(c - target))
        else:
            next_end = min(duration_sec, cur + fixed_sec)

        windows.append((round(cur, 3), round(next_end, 3)))
        cur = next_end

    return windows


def cut_video_chunk(
    src_path: str | Path,
    out_path: str | Path,
    start_sec: float,
    end_sec: float,
    scale_height: int | None = None,
    fps: int | None = None,
) -> Path:
    """Cut a video segment with ffmpeg (fast re-encode for clean keyframe boundaries)."""
    ffmpeg = get_ffmpeg_bin()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.2, end_sec - start_sec)

    vf_parts: list[str] = []
    if scale_height:
        # Ensure even width (-2) for libx264
        vf_parts.append(f"scale=-2:'min({scale_height},ih)'")
    if fps:
        vf_parts.append(f"fps={fps}")

    if not vf_parts:
        # Cold-store segment: fast lossless stream copy (100x faster than re-encoding 4K)
        cmd_copy = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(src_path),
            "-t",
            f"{duration:.3f}",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ]
        proc = subprocess.run(cmd_copy, check=False)
        if proc.returncode == 0 and out.exists() and out.stat().st_size > 1024:
            return out

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(src_path),
        "-t",
        f"{duration:.3f}",
    ]
    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]

    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "26" if scale_height else "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def extract_audio_wav(
    mp4_path: str | Path,
    out_wav_path: str | Path,
    max_duration_sec: float = 30.0,
) -> Path | None:
    """Extract 16kHz mono WAV audio clip."""
    ffmpeg = get_ffmpeg_bin()
    out = Path(out_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(mp4_path),
        "-t",
        f"{max_duration_sec:.2f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(out),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not out.exists() or out.stat().st_size < 100:
        return None
    return out


def segment_media(
    source_path: str | Path,
    video_id: str,
    *,
    strategy: str = "scene",
    min_sec: float = 15.0,
    max_sec: float = 30.0,
    fixed_sec: float = 25.0,
    overlap_sec: float = 3.0,
    index_video_height: int | None = 540,
    index_video_fps: int | None = 2,
    extract_audio: bool = False,
    gps_sidecar_path: str | Path | None = None,
    cold_store_dir: Path | None = None,
) -> tuple[MediaInfo, list[SegmentSpec], list[dict[str, Any]]]:
    """Segment a video (or wrap a single image) into cold-store chunks + optional downscaled indexing copies."""
    src = Path(source_path)
    info = probe_media(src)
    gps_points = parse_gps_sidecar(gps_sidecar_path)
    out_dir = (cold_store_dir or COLD_STORE_DIR) / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if info.media_type == "image":
        lat, lon, note = lookup_gps_for_window(gps_points, 0.0, 1.0)
        dest = out_dir / f"image_000{src.suffix.lower()}"
        if src.resolve() != dest.resolve():
            dest.write_bytes(src.read_bytes())
        return (
            info,
            [
                SegmentSpec(
                    clip_index=0,
                    start_sec=0.0,
                    end_sec=1.0,
                    mp4_path=str(dest),
                    index_mp4_path=None,
                    audio_path=None,
                    lat=lat,
                    lon=lon,
                    location_note=note,
                )
            ],
            gps_points,
        )

    scene_cuts = detect_scene_cuts(src) if strategy == "scene" else []
    windows = compute_segment_windows(
        duration_sec=info.duration_sec,
        strategy=strategy,
        scene_cuts=scene_cuts,
        min_sec=min_sec,
        max_sec=max_sec,
        fixed_sec=fixed_sec,
        overlap_sec=overlap_sec,
    )

    segments: list[SegmentSpec] = []
    for idx, (start_s, end_s) in enumerate(windows):
        cold_mp4 = out_dir / f"clip_{idx:03d}.mp4"
        cut_video_chunk(src, cold_mp4, start_s, end_s)

        idx_mp4_str: str | None = None
        if index_video_height or index_video_fps:
            idx_mp4 = out_dir / f"clip_{idx:03d}_idx.mp4"
            cut_video_chunk(
                cold_mp4,
                idx_mp4,
                0.0,
                max(0.2, end_s - start_s),
                scale_height=index_video_height,
                fps=index_video_fps,
            )
            idx_mp4_str = str(idx_mp4)

        audio_str: str | None = None
        if extract_audio and info.has_audio:
            wav_path = extract_audio_wav(cold_mp4, out_dir / f"clip_{idx:03d}.wav")
            if wav_path:
                audio_str = str(wav_path)

        lat, lon, note = lookup_gps_for_window(gps_points, start_s, end_s)
        segments.append(
            SegmentSpec(
                clip_index=idx,
                start_sec=start_s,
                end_sec=end_s,
                mp4_path=str(cold_mp4),
                index_mp4_path=idx_mp4_str,
                audio_path=audio_str,
                lat=lat,
                lon=lon,
                location_note=note,
            )
        )

    return info, segments, gps_points
