"""Record authentic real-app UI demos from live http://localhost:5173 using Playwright + Google Chrome.

Produces 3 crisp 1920x1080 @ 30fps MP4 segments for the ClipMind launch film:
  1. data/demo/clips/real_ui_maya.mp4    (Desktop laptop viewport — Q3 Strategy Meeting query)
  2. data/demo/clips/real_ui_marcus.mp4  (Mobile phone viewport in sleek bezel — Meta Glasses Park Food Cart + Leaflet MapPin)
  3. data/demo/clips/real_ui_leo.mp4     (Mobile phone viewport in sleek bezel — Fishing Bait Rig Reel + Checklist Card)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from backend.config import DATA_DIR, get_ffmpeg_bin
from backend.demo.render_launch_video import BG_LIGHT, WIDTH, HEIGHT, draw_water_dot_lattice

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
APP_URL = "http://localhost:5173"
CLIPS_DIR = DATA_DIR / "demo" / "clips"
STILLS_DIR = CLIPS_DIR / "ui_stills"
UI_VIDS_DIR = CLIPS_DIR / "ui_videos"


def _still_to_mp4(still_jpg: Path, out_mp4: Path, duration: float = 10.0) -> Path:
    """Turn a photorealistic POV/screen still into a smooth H.264 MP4 for <video> playback."""
    UI_VIDS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(still_jpg),
            "-t",
            f"{duration:.1f}",
            "-vf",
            "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=30,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    return out_mp4


def _make_phone_backdrop_png(out_png: Path, phone_x: int, phone_y: int, phone_w: int, phone_h: int) -> Path:
    """Create a crisp 1920x1080 ambient backdrop with a sleek realistic iPhone bezel frame."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_LIGHT)
    draw = ImageDraw.Draw(img)
    draw_water_dot_lattice(draw, 1.8, (WIDTH * 0.5, HEIGHT * 0.5), ripple_radius=320, ripple_strength=0.35)
    # Soft shadow behind phone
    pad = 16
    draw.rounded_rectangle(
        [phone_x - pad + 10, phone_y - pad + 18, phone_x + phone_w + pad + 10, phone_y + phone_h + pad + 18],
        radius=54,
        fill=(210, 214, 224),
    )
    # Outer dark titanium bezel
    draw.rounded_rectangle(
        [phone_x - pad, phone_y - pad, phone_x + phone_w + pad, phone_y + phone_h + pad],
        radius=50,
        fill=(20, 22, 28),
        outline=(62, 68, 82),
        width=3,
    )
    # Inner screen cutout placeholder
    draw.rounded_rectangle(
        [phone_x, phone_y, phone_x + phone_w, phone_y + phone_h],
        radius=36,
        fill=(250, 249, 247),
    )
    img.save(out_png)
    return out_png


def _record_scene(
    *,
    name: str,
    viewport: tuple[int, int],
    query_text: str,
    response_payload: dict,
    clip_mp4: Path,
    still_jpg: Path,
    target_duration: float,
    scroll_after_result: int = 0,
    is_phone: bool = False,
) -> Path:
    ffmpeg = get_ffmpeg_bin()
    clip_bytes = clip_mp4.read_bytes()
    still_bytes = still_jpg.read_bytes()
    out_mp4 = CLIPS_DIR / f"real_ui_{name}.mp4"

    with tempfile.TemporaryDirectory(prefix=f"pw_ui_{name}_") as tmpdir:
        tmp = Path(tmpdir)
        vw, vh = viewport

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROME_BIN,
                headless=True,
                args=[
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-blink-features=AutomationControlled",
                ],
            )
            context = browser.new_context(
                viewport={"width": vw, "height": vh},
                device_scale_factor=1,
                record_video_dir=str(tmp),
                record_video_size={"width": vw, "height": vh},
            )
            page = context.new_page()

            # Intercept /api/search with realistic 1.9s retrieval pause so our real spinner shows
            def handle_search(route):
                time.sleep(1.9)
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(response_payload),
                )

            def handle_video_media(route):
                route.fulfill(
                    status=200,
                    content_type="video/mp4",
                    headers={"Accept-Ranges": "bytes", "Content-Length": str(len(clip_bytes))},
                    body=clip_bytes,
                )

            def handle_frame_media(route):
                route.fulfill(
                    status=200,
                    content_type="image/jpeg",
                    body=still_bytes,
                )

            def handle_examples(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({"examples": []}),
                )

            page.route("**/api/search", handle_search)
            page.route("**/api/media/video/**", handle_video_media)
            page.route("**/api/media/clip/**", handle_video_media)
            page.route("**/api/media/frame/**", handle_frame_media)
            page.route("**/api/examples", handle_examples)

            page.goto(APP_URL, wait_until="networkidle")
            # Collapse sidebar immediately so the video shows ONLY the zoomed-in ClipMind canvas (no indexed list)
            aside = page.locator("aside")
            if aside.count() > 0:
                collapse_btn = aside.locator("button").nth(1)
                try:
                    collapse_btn.click(timeout=1500)
                except Exception:
                    pass
            page.wait_for_timeout(450)

            # Focus real composer input & type naturally character-by-character
            inp = page.locator("input[type='text']").first
            inp.click()
            page.wait_for_timeout(200)
            inp.type(query_text, delay=34)
            page.wait_for_timeout(280)
            inp.press("Enter")

            # Wait for real React result view to appear (after 1.9s spinner)
            page.wait_for_selector("video", timeout=10000)
            # Play video frame visibly
            page.evaluate("document.querySelectorAll('video').forEach(v => { v.muted = true; v.play().catch(()=>{}); })")
            page.wait_for_timeout(2400)

            if scroll_after_result > 0:
                # Smooth scroll inside <main> to showcase ActionCard (MapPin / Checklist)
                page.evaluate(
                    f"document.querySelector('main')?.scrollTo({{ top: {scroll_after_result}, behavior: 'smooth' }})"
                )
                page.wait_for_timeout(2800)
            else:
                page.wait_for_timeout(2400)

            video_path = Path(page.video.path())
            context.close()
            browser.close()

        # Trim initial 0.7s (sidebar collapse) and normalize to crisp 1920x1080 @ 30fps
        if not is_phone:
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    "0.75",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{target_duration:.2f}",
                    "-vf",
                    f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=#faf9f7,fps=30,setsar=1",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_mp4),
                ],
                check=True,
            )
        else:
            # Composite phone recording cleanly inside centered sleek iPhone bezel on 1920x1080 backdrop
            phone_w, phone_h = 460, 940
            phone_x = (WIDTH - phone_w) // 2
            phone_y = (HEIGHT - phone_h) // 2
            bg_png = _make_phone_backdrop_png(tmp / "phone_bg.png", phone_x, phone_y, phone_w, phone_h)
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    str(bg_png),
                    "-ss",
                    "0.75",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{target_duration:.2f}",
                    "-filter_complex",
                    f"[1:v]scale={phone_w}:{phone_h}:force_original_aspect_ratio=increase,crop={phone_w}:{phone_h},fps=30,setsar=1[ph];"
                    f"[0:v][ph]overlay={phone_x}:{phone_y}:shortest=1[out]",
                    "-map",
                    "[out]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_mp4),
                ],
                check=True,
            )

    print(f"Recorded REAL UI: {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    return out_mp4


def main() -> None:
    meeting_mp4 = _still_to_mp4(STILLS_DIR / "ui_still_meeting.jpg", UI_VIDS_DIR / "meeting_frame.mp4")
    park_mp4 = _still_to_mp4(STILLS_DIR / "ui_still_park_pov.jpg", UI_VIDS_DIR / "park_pov.mp4")
    bait_mp4 = _still_to_mp4(STILLS_DIR / "ui_still_bait_reel.jpg", UI_VIDS_DIR / "bait_reel.mp4")

    # 1. Maya's Laptop UI (Desktop 1280x720 -> 1920x1080)
    _record_scene(
        name="maya",
        viewport=(1280, 720),
        query_text="In my 2-hour design review meeting, what did Alex change on the checkout flow?",
        response_payload={
            "query": "In my 2-hour design review meeting, what did Alex change on the checkout flow?",
            "answer": "At 01:14:22 in your 2h 14m Design Review recording, Alex walked through the mobile Order Summary checkout screen ($48.00 total) and recommended collapsing shipping & tax lines so the primary Pay Now button stays above the fold.",
            "clips": [
                {
                    "video_id": "vid_demo_meeting",
                    "clip_id": "demo_meeting_c001",
                    "filename": "design_review_sync_2h14m.mp4",
                    "media_type": "video",
                    "start_sec": 2.0,
                    "end_sec": 9.0,
                    "best_frame_ts": 4.0,
                    "thumbnail_path": "demo_meeting_thumb.jpg",
                    "why_relevant": "Shared Figma canvas shows mobile Order Summary checkout mockup while Alex explains CTA placement.",
                    "score": 0.96,
                    "context_tag": "Screen Recording · Meet",
                    "lat": None,
                    "lon": None,
                }
            ],
            "action_card": {
                "type": "moment_summary",
                "title": "Checkout Flow Feedback — 01:14:22",
                "highlights": [
                    "Collapse Subtotal, Shipping ($5) & Tax ($3) into expandable summary",
                    "Keep the blue Pay Now CTA anchored above the fold on mobile",
                    "Follow-up: ship revised Figma checkout prototype before Friday handoff",
                ],
            },
            "trace": [
                {"step": 1, "tool": "search_clips", "args": {"query": "design review checkout flow Alex"}, "latency_ms": 42, "summary": "3-way RRF found 1 top hit (design_review_sync_2h14m.mp4 @ 01:14:22)"},
                {"step": 2, "tool": "inspect_moment", "args": {"clip_id": "demo_meeting_c001"}, "latency_ms": 1180, "summary": "Verified Figma Order Summary mockup & spoken feedback"},
            ],
            "query_cost_usd": 0.00142,
            "query_tokens": {"input": 4210, "output": 318},
        },
        clip_mp4=meeting_mp4,
        still_jpg=STILLS_DIR / "ui_still_meeting.jpg",
        target_duration=11.5,
        scroll_after_result=140,
        is_phone=False,
    )

    # 2. Marcus's Phone UI (Mobile 430x880 -> Centered iPhone Bezel on 1920x1080)
    _record_scene(
        name="marcus",
        viewport=(430, 880),
        query_text="Where did my Meta AI glasses capture that red food cart in the park a few days ago?",
        response_payload={
            "query": "Where did my Meta AI glasses capture that red food cart in the park a few days ago?",
            "answer": "Your Meta AI glasses captured the red street food cart for 2.4 seconds during your Central Park morning run near Conservatory East Path (120m east of your current trail).",
            "clips": [
                {
                    "video_id": "vid_demo_park",
                    "clip_id": "demo_park_c001",
                    "filename": "meta_glasses_central_park_run.mp4",
                    "media_type": "video",
                    "start_sec": 2.0,
                    "end_sec": 9.0,
                    "best_frame_ts": 4.0,
                    "thumbnail_path": "demo_park_thumb.jpg",
                    "why_relevant": "First-person Meta glasses POV passes red umbrella food cart along tree-lined Central Park path.",
                    "score": 0.94,
                    "context_tag": "Meta AI Glasses · Park",
                    "lat": 40.7745,
                    "lon": -73.9654,
                }
            ],
            "action_card": {
                "type": "map_pin",
                "title": "Red Food Cart — Conservatory East Path",
                "lat": 40.7745,
                "lon": -73.9654,
                "landmark_note": "Central Park East Drive · 120m east of your run route",
                "timestamp_sec": 496.0,
            },
            "trace": [
                {"step": 1, "tool": "search_clips", "args": {"query": "red food cart Central Park Meta glasses"}, "latency_ms": 48, "summary": "Algorithmic RRF + HSV radar matched frame @ 08:16 with GPS pin (40.7745, -73.9654)"},
            ],
            "query_cost_usd": 0.00118,
            "query_tokens": {"input": 3420, "output": 244},
        },
        clip_mp4=park_mp4,
        still_jpg=STILLS_DIR / "ui_still_park_pov.jpg",
        target_duration=11.0,
        scroll_after_result=360,
        is_phone=True,
    )

    # 3. Leo's Phone UI (Mobile 430x880 -> Centered iPhone Bezel on 1920x1080)
    _record_scene(
        name="leo",
        viewport=(430, 880),
        query_text="That Instagram reel I watched last night showing a bait hooking technique for bass",
        response_payload={
            "query": "That Instagram reel I watched last night showing a bait hooking technique for bass",
            "answer": "Found the saved fishing reel from last night (21:44) demonstrating the weedless Texas-Rig soft bait hook technique for bass at 0:14–0:29.",
            "clips": [
                {
                    "video_id": "vid_demo_bait",
                    "clip_id": "demo_bait_c001",
                    "filename": "instagram_scroll_fishing_reels.mp4",
                    "media_type": "video",
                    "start_sec": 2.0,
                    "end_sec": 9.0,
                    "best_frame_ts": 4.0,
                    "thumbnail_path": "demo_bait_thumb.jpg",
                    "why_relevant": "Close-up reel demonstrating weedless Texas-Rig soft plastic lure hooking on an EWG offset hook.",
                    "score": 0.95,
                    "context_tag": "Instagram Reel",
                    "lat": None,
                    "lon": None,
                }
            ],
            "action_card": {
                "type": "recipe",
                "title": "Texas-Rig Soft Bait (No-Slip)",
                "ingredients": [
                    "3/0 EWG offset worm hook",
                    "Soft plastic creature/worm bait",
                    "1/4 oz bullet weight",
                ],
                "steps": [
                    "Insert hook point 1/4 inch straight into the nose of the soft bait",
                    "Bring point out the side and slide bait all the way up to the hook eye",
                    "Rotate hook 180° and push point straight through the body",
                    "Skin-hook the tip flush into the back so the rig stays weedless",
                ],
                "prep_note": "From saved Instagram Reel @ 0:14–0:29",
            },
            "trace": [
                {"step": 1, "tool": "search_clips", "args": {"query": "Instagram reel bait hooking technique bass"}, "latency_ms": 39, "summary": "3-way RRF matched instagram_scroll_fishing_reels.mp4 @ 0:14"},
            ],
            "query_cost_usd": 0.00125,
            "query_tokens": {"input": 3680, "output": 290},
        },
        clip_mp4=bait_mp4,
        still_jpg=STILLS_DIR / "ui_still_bait_reel.jpg",
        target_duration=11.0,
        scroll_after_result=360,
        is_phone=True,
    )


if __name__ == "__main__":
    main()
