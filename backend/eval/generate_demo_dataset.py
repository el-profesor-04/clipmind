"""Generate realistic multi-scene test videos + GPS sidecars and seed a pre-indexed ClipMind library.

Creates 3 realistic open/synthetic test recordings in data/test_videos/:
  1. social_scroll_recipes_and_desks.mp4 (66s) — Instagram Dalgona coffee reel (no blender),
     Browser standing desk price comparison, and Espresso tutorial.
  2. park_walk_pov.mp4 (54s) + park_walk_pov.json — Park walk POV with a fleeting 3-second
     red ice cream cart, conservatory fountain, and coffee kiosk with GPS coordinates.
  3. cafe_scroll_day2.mp4 (42s) — Day 2 screen scroll with FlexiSpot E7 Pro price & Matcha recipe
     (for cross-clip entity graph queries).

Also optionally downloads a tiny CC-licensed sample video if network is available.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from backend.config import TEST_VIDEOS_DIR, get_ffmpeg_bin, get_settings
from backend.db import (
    init_db,
    insert_clip_text_embedding,
    insert_frame_embeddings,
    log_api_cost,
    upsert_clip,
    upsert_entities,
    upsert_video,
)
from backend.ingest.keyframes import extract_dedup_keyframes, get_embedding_engine
from backend.ingest.segmenter import segment_media


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_scene_frame(
    width: int,
    height: int,
    bg_color: tuple[int, int, int],
    accent_color: tuple[int, int, int],
    header: str,
    title: str,
    lines: list[str],
    badge: str = "",
    illustration: str | None = None,
    frame_idx: int = 0,
) -> Image.Image:
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    # Top bar
    draw.rectangle([0, 0, width, 64], fill=(15, 20, 30))
    f_hdr = _load_font(22)
    f_title = _load_font(34)
    f_body = _load_font(24)
    f_small = _load_font(18)

    draw.text((24, 20), header, fill=(180, 210, 255), font=f_hdr)
    if badge:
        draw.rounded_rectangle([width - 210, 14, width - 20, 50], radius=12, fill=accent_color)
        draw.text((width - 196, 21), badge, fill=(255, 255, 255), font=f_small)

    # Simple vector illustration for classical visual keyframe signal
    if illustration == "ice_cream_cart":
        # Sunny park sky + green grass + bright red ice cream cart with striped umbrella
        draw.rectangle([0, 64, width, int(height * 0.58)], fill=(125, 195, 245))
        draw.rectangle([0, int(height * 0.58), width, height], fill=(74, 150, 82))
        # Path
        draw.polygon(
            [(width // 2 - 120, height), (width // 2 + 120, height), (width // 2 + 45, int(height * 0.58)), (width // 2 - 45, int(height * 0.58))],
            fill=(195, 185, 165),
        )
        # Red cart body
        cx = width // 2 + (frame_idx % 4) * 8 - 16
        cy = int(height * 0.55)
        draw.rectangle([cx - 95, cy - 30, cx + 95, cy + 55], fill=(220, 38, 38), outline=(255, 255, 255), width=4)
        # Wheels
        draw.ellipse([cx - 75, cy + 40, cx - 35, cy + 80], fill=(30, 30, 30), outline=(240, 240, 240), width=3)
        draw.ellipse([cx + 35, cy + 40, cx + 75, cy + 80], fill=(30, 30, 30), outline=(240, 240, 240), width=3)
        # Umbrella pole + red/white canopy
        draw.rectangle([cx - 4, cy - 120, cx + 4, cy - 30], fill=(240, 240, 240))
        draw.pieslice([cx - 115, cy - 185, cx + 115, cy - 55], 180, 360, fill=(239, 68, 68), outline=(255, 255, 255), width=3)
        draw.text((cx - 76, cy - 8), "GELATO & ICE CREAM", fill=(255, 255, 255), font=f_small)
    elif illustration == "park_trees":
        draw.rectangle([0, 64, width, int(height * 0.55)], fill=(135, 200, 245))
        draw.rectangle([0, int(height * 0.55), width, height], fill=(68, 138, 76))
        for tx in (130, 320, 660, 820):
            draw.rectangle([tx - 12, 230, tx + 12, 340], fill=(110, 74, 48))
            draw.ellipse([tx - 55, 140, tx + 55, 250], fill=(42, 118, 56))
    elif illustration == "coffee_cup":
        # Warm cafe background + iced coffee glass with whipped dalgona foam
        draw.rounded_rectangle([width - 290, 120, width - 60, height - 60], radius=24, fill=(45, 32, 24))
        gx, gy = width - 175, 280
        draw.rectangle([gx - 55, gy - 40, gx + 55, gy + 115], fill=(245, 238, 224), outline=(255, 255, 255), width=3)
        draw.rectangle([gx - 52, gy - 75, gx + 52, gy - 35], fill=(196, 132, 74))
        draw.text((gx - 46, gy + 25), "ICED MILK", fill=(110, 85, 65), font=f_small)

    # Content Card
    card_w = width - 340 if illustration == "coffee_cup" else width - 80
    card_top = 88 if illustration not in {"ice_cream_cart", "park_trees"} else height - 155
    draw.rounded_rectangle([40, card_top, 40 + card_w, height - 30], radius=18, fill=(22, 28, 42))
    draw.rectangle([40, card_top, 48, height - 30], fill=accent_color)

    draw.text((68, card_top + 18), title, fill=(255, 255, 255), font=f_title)
    y = card_top + 70
    for line in lines:
        draw.text((68, y), line, fill=(215, 225, 240), font=f_body)
        y += 36

    return img


def _render_scenes_to_mp4(
    scenes: list[dict[str, Any]],
    out_mp4: Path,
    width: int = 960,
    height: int = 540,
    fps: int = 2,
) -> Path:
    """Render a list of scene dicts into a real H.264 MP4 with audio track using ffmpeg."""
    ffmpeg = get_ffmpeg_bin()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    total_dur = sum(s["duration"] for s in scenes)

    with tempfile.TemporaryDirectory(prefix="clipmind_gen_") as tmpdir:
        tmp = Path(tmpdir)
        frame_num = 0
        for scene in scenes:
            n_frames = max(1, int(round(scene["duration"] * fps)))
            for f_i in range(n_frames):
                img = _draw_scene_frame(
                    width=width,
                    height=height,
                    bg_color=scene["bg"],
                    accent_color=scene["accent"],
                    header=scene["header"],
                    title=scene["title"],
                    lines=scene["lines"],
                    badge=scene.get("badge", ""),
                    illustration=scene.get("illustration"),
                    frame_idx=f_i,
                )
                img.save(tmp / f"frame_{frame_num:05d}.png")
                frame_num += 1

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "frame_%05d.png"),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=320:duration={total_dur}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
    return out_mp4


DEMO_CORPUS_SPEC: list[dict[str, Any]] = [
    {
        "video_id": "vid_demo_scroll1",
        "filename": "social_scroll_recipes_and_desks.mp4",
        "scenes": [
            {
                "duration": 22,
                "bg": (34, 24, 20),
                "accent": (217, 119, 6),
                "header": "Instagram Reels • @baristahome",
                "badge": "NO BLENDER",
                "title": "Dalgona Whipped Coffee (Hand Whisk)",
                "lines": [
                    "2 tbsp instant coffee + 2 tbsp sugar + 2 tbsp hot water",
                    "Whisk briskly by hand in a mixing bowl for 3 minutes",
                    "No blender or electric mixer needed — forms stiff glossy peaks",
                    "Spoon foam over cold oat milk and ice cubes",
                ],
                "illustration": "coffee_cup",
                "meta": {
                    "summary": "Instagram Reel showing how to make whipped Dalgona coffee by hand without a blender using instant coffee, sugar, and hot water whisked for 3 minutes over iced oat milk.",
                    "ocr_text": "@baristahome | Dalgona Whipped Coffee (Hand Whisk) | NO BLENDER | 2 tbsp instant coffee, 2 tbsp sugar, 2 tbsp hot water | Whisk 3 minutes | Cold oat milk + ice",
                    "spoken_quotes": "You do not need a blender or electric mixer. Just whisk two tablespoons each of instant coffee, sugar, and hot water for three minutes until stiff glossy peaks form, then spoon over iced oat milk.",
                    "audio_cues": "lo-fi acoustic guitar music, metal whisk tapping glass bowl",
                    "context_tag": "Instagram",
                    "entities": [
                        {"name": "Dalgona Coffee", "type": "food"},
                        {"name": "Instagram", "type": "app"},
                        {"name": "Oat Milk", "type": "food"},
                    ],
                },
            },
            {
                "duration": 22,
                "bg": (18, 26, 44),
                "accent": (59, 130, 246),
                "header": "Chrome Browser • Standing Desk Comparison",
                "badge": "PRICE CHECK",
                "title": "Standing Desk Deals — Day 1 Research",
                "lines": [
                    "FlexiSpot E7 Dual-Motor: $399 (355 lb capacity, 15-yr warranty)",
                    "Uplift V2 Commercial: $599 (355 lb capacity, bamboo top)",
                    "Autonomous SmartDesk Pro: $449 (310 lb capacity, 7-yr warranty)",
                    "Best value pick under $450: FlexiSpot E7 at $399",
                ],
                "meta": {
                    "summary": "Web browser screen recording comparing three standing desk models and their prices: FlexiSpot E7 ($399), Uplift V2 ($599), and Autonomous SmartDesk Pro ($449).",
                    "ocr_text": "FlexiSpot E7 Dual-Motor $399 15-yr warranty | Uplift V2 Commercial $599 bamboo top | Autonomous SmartDesk Pro $449 7-yr warranty",
                    "spoken_quotes": "FlexiSpot E7 is currently on sale for 399 dollars compared to Uplift V2 at 599.",
                    "audio_cues": "mouse scroll clicks, keyboard taps",
                    "context_tag": "Browser",
                    "entities": [
                        {"name": "Standing Desk", "type": "product"},
                        {"name": "FlexiSpot E7", "type": "product"},
                        {"name": "Uplift V2", "type": "product"},
                        {"name": "Autonomous SmartDesk Pro", "type": "product"},
                    ],
                },
            },
            {
                "duration": 22,
                "bg": (28, 22, 32),
                "accent": (168, 85, 247),
                "header": "YouTube Shorts • Dialing In Espresso",
                "badge": "BARISTA TIP",
                "title": "Espresso Dial-In Cheat Sheet",
                "lines": [
                    "Dose: 18.0g medium-roast beans in 58mm portafilter",
                    "Grinder setting: #14 fine (DF64 flat burr grinder)",
                    "Target yield: 36g liquid espresso in 27 seconds at 9 bar",
                    "Water temperature: 93°C (200°F) for sweet chocolate notes",
                ],
                "meta": {
                    "summary": "YouTube Short explaining an espresso dial-in recipe: 18g dose at grinder setting #14 yielding 36g in 27 seconds at 93°C.",
                    "ocr_text": "Dose 18.0g | Grinder setting #14 (DF64) | Yield 36g in 27 seconds | 9 bar | 93C / 200F",
                    "spoken_quotes": "Start at grind setting fourteen on the DF64 and aim for eighteen grams in, thirty-six grams out in twenty-seven seconds.",
                    "audio_cues": "espresso pump hum, grinder burr sound",
                    "context_tag": "YouTube",
                    "entities": [
                        {"name": "Espresso", "type": "food"},
                        {"name": "DF64 Grinder", "type": "product"},
                        {"name": "YouTube", "type": "app"},
                    ],
                },
            },
        ],
    },
    {
        "video_id": "vid_demo_parkwalk",
        "filename": "park_walk_pov.mp4",
        "gps": [
            {"t": 5.0, "lat": 37.7694, "lon": -122.4862, "note": "Golden Gate Park — Main Meadow Trail"},
            {"t": 22.0, "lat": 37.7726, "lon": -122.4602, "note": "Conservatory of Flowers East Path (Ice Cream Cart)"},
            {"t": 44.0, "lat": 37.7712, "lon": -122.4685, "note": "Botanical Garden West Gate Bench"},
        ],
        "scenes": [
            {
                "duration": 18,
                "bg": (34, 70, 48),
                "accent": (16, 185, 129),
                "header": "POV Walk • Golden Gate Park",
                "badge": "GPS LOGGED",
                "title": "Main Meadow Morning Walk",
                "lines": [
                    "Walking east along the shaded tree-lined trail",
                    "Joggers passing by the cypress grove",
                ],
                "illustration": "park_trees",
                "meta": {
                    "summary": "First-person POV walk along the shaded tree-lined Main Meadow trail in Golden Gate Park with joggers passing by.",
                    "ocr_text": "Golden Gate Park — Main Meadow Trail",
                    "spoken_quotes": "Nice cool morning for a walk through the park.",
                    "audio_cues": "footsteps on gravel, birds chirping, wind in trees",
                    "context_tag": "Park",
                    "entities": [
                        {"name": "Golden Gate Park", "type": "place"},
                        {"name": "Main Meadow Trail", "type": "place"},
                    ],
                },
            },
            {
                "duration": 18,
                "bg": (34, 70, 48),
                "accent": (239, 68, 68),
                "header": "POV Walk • Conservatory East Path",
                "badge": "FLEETING 3s",
                "title": "Red Gelato & Ice Cream Cart",
                "lines": [
                    "Bright red pushcart with striped umbrella near Conservatory",
                    "Pistachio & mango gelato $5 — parked by the east lawn",
                ],
                "illustration": "ice_cream_cart",
                "meta": {
                    "summary": "First-person POV passing a bright red gelato and ice cream pushcart with a red-and-white striped umbrella parked along the Conservatory of Flowers East Path.",
                    "ocr_text": "GELATO & ICE CREAM | Pistachio & mango gelato $5",
                    "spoken_quotes": "",
                    "audio_cues": "ice cream cart bell jingle, park chatter",
                    "context_tag": "Park",
                    "entities": [
                        {"name": "Ice Cream Cart", "type": "place"},
                        {"name": "Conservatory of Flowers", "type": "place"},
                        {"name": "Golden Gate Park", "type": "place"},
                    ],
                },
            },
            {
                "duration": 18,
                "bg": (34, 70, 48),
                "accent": (14, 165, 233),
                "header": "POV Walk • Botanical Garden Gate",
                "badge": "GPS LOGGED",
                "title": "West Gate Bench & Map Board",
                "lines": [
                    "Resting by the stone bench near the Botanical Garden entrance",
                    "Trail map shows 1.8 mile loop back to 9th Ave",
                ],
                "illustration": "park_trees",
                "meta": {
                    "summary": "First-person POV stopping at a stone bench near the Botanical Garden West Gate looking at a trail map showing a 1.8 mile loop.",
                    "ocr_text": "Botanical Garden West Gate | 1.8 mile loop to 9th Ave",
                    "spoken_quotes": "That was a solid two mile loop.",
                    "audio_cues": "fountain water splashing, distant streetcar bell",
                    "context_tag": "Park",
                    "entities": [
                        {"name": "Botanical Garden", "type": "place"},
                        {"name": "Golden Gate Park", "type": "place"},
                    ],
                },
            },
        ],
    },
    {
        "video_id": "vid_demo_scroll2",
        "filename": "cafe_scroll_day2.mp4",
        "scenes": [
            {
                "duration": 21,
                "bg": (20, 30, 48),
                "accent": (14, 165, 233),
                "header": "Safari • Standing Desk Flash Sale (Day 2)",
                "badge": "DAY 2 DEAL",
                "title": "FlexiSpot E7 Pro & Jarvis Price Drop",
                "lines": [
                    "FlexiSpot E7 Pro C-Frame: $469 (440 lb capacity, USB-C keypad)",
                    "Herman Miller Jarvis Bamboo: $645 (free cable tray promo)",
                    "Note: FlexiSpot E7 base model still $399 vs E7 Pro $469",
                ],
                "meta": {
                    "summary": "Day 2 Safari screen recording of a standing desk flash sale listing FlexiSpot E7 Pro at $469 and Herman Miller Jarvis Bamboo at $645.",
                    "ocr_text": "FlexiSpot E7 Pro C-Frame $469 440 lb USB-C keypad | Herman Miller Jarvis Bamboo $645 | E7 base $399",
                    "spoken_quotes": "The E7 Pro is seventy dollars more than yesterday's E7 at 469.",
                    "audio_cues": "cafe espresso machine hiss, soft jazz",
                    "context_tag": "Browser",
                    "entities": [
                        {"name": "Standing Desk", "type": "product"},
                        {"name": "FlexiSpot E7", "type": "product"},
                        {"name": "FlexiSpot E7 Pro", "type": "product"},
                        {"name": "Herman Miller Jarvis", "type": "product"},
                    ],
                },
            },
            {
                "duration": 21,
                "bg": (24, 42, 32),
                "accent": (34, 197, 94),
                "header": "TikTok • Ceremonial Matcha Latte",
                "badge": "RECIPE",
                "title": "Iced Honey Oat Matcha Latte",
                "lines": [
                    "Sift 3g ceremonial matcha into chawan bowl",
                    "Add 40ml water at 78°C and bamboo-whisk in W motion for 30s",
                    "Pour over 180ml iced oat milk + 1 tsp wildflower honey",
                ],
                "illustration": "coffee_cup",
                "meta": {
                    "summary": "TikTok recipe video for an iced honey oat matcha latte using 3g sifted ceremonial matcha whisked in 40ml of 78°C water over iced oat milk and honey.",
                    "ocr_text": "3g ceremonial matcha | 40ml water 78C | Bamboo whisk W motion 30s | 180ml oat milk + 1 tsp honey",
                    "spoken_quotes": "Never use boiling water on matcha, keep it around seventy-eight degrees Celsius and whisk in a W motion.",
                    "audio_cues": "bamboo chasen whisking sound, ice clinking",
                    "context_tag": "TikTok",
                    "entities": [
                        {"name": "Matcha Latte", "type": "food"},
                        {"name": "Oat Milk", "type": "food"},
                        {"name": "TikTok", "type": "app"},
                    ],
                },
            },
        ],
    },
]


def generate_test_videos(out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Generate the 3 realistic multi-scene test MP4s + GPS JSON sidecar in data/test_videos/."""
    target = out_dir or TEST_VIDEOS_DIR
    target.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []

    for spec in DEMO_CORPUS_SPEC:
        mp4_path = target / spec["filename"]
        if not mp4_path.exists():
            _render_scenes_to_mp4(spec["scenes"], mp4_path)
        gps_path: Path | None = None
        if spec.get("gps"):
            gps_path = target / f"{mp4_path.stem}.json"
            gps_path.write_text(json.dumps(spec["gps"], indent=2), encoding="utf-8")
        generated.append(
            {
                "video_id": spec["video_id"],
                "mp4_path": mp4_path,
                "gps_path": gps_path,
                "spec": spec,
            }
        )
    return generated


def seed_demo_library(db_path: Path | str | None = None) -> dict[str, Any]:
    """Generate demo videos and populate SQLite with pure-algorithmic text + classical visual descriptors.

    Uses the ground-truth structured episodic metadata for zero-cost demo seeding
    (simulating Muse Ember low-effort indexing output & logging realistic cost telemetry).
    """
    settings = get_settings()
    init_db(db_path)
    embedder = get_embedding_engine()
    items = generate_test_videos()

    total_clips = 0
    total_frames = 0
    total_entities = 0

    for item in items:
        spec = item["spec"]
        vid = spec["video_id"]
        info, segments, gps_points = segment_media(
            item["mp4_path"],
            vid,
            strategy="scene",
            min_sec=15.0,
            max_sec=30.0,
            index_video_height=540,
            index_video_fps=2,
            gps_sidecar_path=item["gps_path"],
        )

        upsert_video(
            video_id=vid,
            filename=spec["filename"],
            source_path=str(item["mp4_path"]),
            duration_sec=info.duration_sec,
            width=info.width,
            height=info.height,
            media_type="video",
            gps_json=json.dumps(gps_points) if gps_points else None,
            db_path=db_path,
        )

        # Map each segment midpoint to its corresponding scene metadata
        scene_bounds: list[tuple[float, float, dict[str, Any]]] = []
        cursor = 0.0
        for sc in spec["scenes"]:
            scene_bounds.append((cursor, cursor + sc["duration"], sc["meta"]))
            cursor += sc["duration"]

        for seg in segments:
            clip_id = f"{vid}_c{seg.clip_index:03d}"
            mid = 0.5 * (seg.start_sec + seg.end_sec)
            meta = scene_bounds[-1][2]
            for s0, s1, m in scene_bounds:
                if s0 <= mid <= s1:
                    meta = m
                    break

            kf_list = extract_dedup_keyframes(
                seg.mp4_path,
                clip_id,
                clip_start_sec=seg.start_sec,
                interval_sec=settings.keyframe_interval_sec,
                phash_threshold=settings.phash_threshold,
            )
            thumb = kf_list[0].frame_path if kf_list else None

            upsert_clip(
                clip_id=clip_id,
                video_id=vid,
                clip_index=seg.clip_index,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                mp4_path=seg.mp4_path,
                thumbnail_path=thumb,
                summary=meta["summary"],
                ocr_text=meta["ocr_text"],
                spoken_quotes=meta["spoken_quotes"],
                audio_cues=meta["audio_cues"],
                context_tag=meta["context_tag"],
                lat=seg.lat,
                lon=seg.lon,
                location_note=seg.location_note,
                raw_json=meta,
                indexed_by="seed:demo-corpus",
                db_path=db_path,
            )

            if kf_list:
                fvecs = embedder.encode_images([kf.frame_path for kf in kf_list])
                insert_frame_embeddings(
                    [
                        {
                            "frame_id": kf.frame_id,
                            "clip_id": clip_id,
                            "timestamp_sec": kf.timestamp_sec,
                            "frame_path": kf.frame_path,
                            "phash": kf.phash,
                            "model_name": settings.visual_embed_model,
                            "vector": fvecs[i],
                        }
                        for i, kf in enumerate(kf_list)
                    ],
                    db_path=db_path,
                )
                total_frames += len(kf_list)

            combined = " | ".join(
                p
                for p in (
                    meta["context_tag"],
                    meta["summary"],
                    meta["ocr_text"],
                    meta["spoken_quotes"],
                    meta["audio_cues"],
                )
                if p
            )
            tvec = embedder.encode_text([combined])[0]
            insert_clip_text_embedding(
                clip_id=clip_id,
                model_name=settings.text_embed_model,
                vector=tvec,
                db_path=db_path,
            )

            linked = upsert_entities(clip_id, meta["entities"], db_path=db_path)
            total_entities += len(linked)
            total_clips += 1

            log_api_cost(
                provider="local",
                model="demo-seed",
                prompt_type="index_clip",
                reasoning_effort="low",
                clip_id=clip_id,
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                latency_ms=10,
                db_path=db_path,
            )

    return {
        "videos": len(items),
        "clips": total_clips,
        "frames": total_frames,
        "entities": total_entities,
    }


if __name__ == "__main__":
    summary = seed_demo_library()
    print(json.dumps(summary, indent=2))
