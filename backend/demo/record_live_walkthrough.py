"""Record a 25-second live walkthrough of the REAL ClipMind app (no mocks) against live http://localhost:5173.

Shows judges the real features built during the hackathon:
  1. Real sidebar with 30+ real indexed videos (cooking, baking, driving, Ego4D POV)
  2. Real Open Loops proactive memory tab (auto-extracted sightings/object states)
  3. Real Usage & Ledger tab (live Meta muse-ember-1.0 token counts, cost/hr, call trace)
  4. Real Live Lens mode (instant visual memory recall)
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from backend.config import DATA_DIR, get_ffmpeg_bin

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
APP_URL = "http://localhost:5173"
OUT_MP4 = DATA_DIR / "demo" / "clips" / "real_live_walkthrough.mp4"


def main() -> Path:
    ffmpeg = get_ffmpeg_bin()
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    vw, vh = 1280, 720

    with tempfile.TemporaryDirectory(prefix="pw_walkthrough_") as tmpdir:
        tmp = Path(tmpdir)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROME_BIN,
                headless=True,
                args=["--autoplay-policy=no-user-gesture-required"],
            )
            context = browser.new_context(
                viewport={"width": vw, "height": vh},
                device_scale_factor=1,
                record_video_dir=str(tmp),
                record_video_size={"width": vw, "height": vh},
            )
            page = context.new_page()
            page.goto(APP_URL, wait_until="networkidle")
            page.wait_for_timeout(1600)

            # 1. Smoothly scroll the real Indexed Media list in the sidebar (shows real corpus!)
            page.evaluate(
                """() => {
                    const list = document.querySelector('aside .overflow-y-auto');
                    if (list) list.scrollTo({ top: 260, behavior: 'smooth' });
                }"""
            )
            page.wait_for_timeout(2000)

            # 2. Click real "Open Loops" tab in sidebar (proactive memory auto-extracted by Ember)
            page.locator("aside nav button", has_text="Open Loops").click()
            page.wait_for_timeout(2600)
            page.evaluate(
                "document.querySelector('main')?.scrollTo({ top: 260, behavior: 'smooth' })"
            )
            page.wait_for_timeout(2200)

            # 3. Click real "Usage & Ledger" tab (live Meta muse-ember-1.0 spend, tokens, call ledger!)
            page.locator("aside nav button", has_text="Usage & Ledger").click()
            page.wait_for_timeout(3200)
            page.evaluate(
                "document.querySelector('main')?.scrollTo({ top: 340, behavior: 'smooth' })"
            )
            page.wait_for_timeout(3200)

            # 4. Click real "Live Lens" tab (instant visual Look & Recall)
            page.locator("aside nav button", has_text="Live Lens").click()
            page.wait_for_timeout(2600)

            # 5. Click back to "Recall" & toggle Dark Mode briefly to showcase Light/Dark editorial UI
            page.locator("aside nav button", has_text="Recall").click()
            page.wait_for_timeout(1400)
            dark_btn = page.locator("aside button", has_text="Dark")
            if dark_btn.count() > 0:
                dark_btn.first.click()
                page.wait_for_timeout(2200)

            vid_path = Path(page.video.path())
            context.close()
            browser.close()

        # Normalize to crisp 1920x1080 @ 30fps, 22.0s clean walkthrough
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                "0.5",
                "-i",
                str(vid_path),
                "-t",
                "21.5",
                "-vf",
                "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=#faf9f7,fps=30,setsar=1",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(OUT_MP4),
            ],
            check=True,
        )

    print(f"Recorded live walkthrough: {OUT_MP4} ({OUT_MP4.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    return OUT_MP4


if __name__ == "__main__":
    main()
