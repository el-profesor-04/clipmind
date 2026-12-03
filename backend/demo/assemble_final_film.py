"""Assemble the complete 1080p 30fps ClipMind Product Launch Film (Hybrid Live-Action + Zoomed-In Laptop/Phone UI + Locked v3 Score).

Splices all 7 real generated live-action clips in data/demo/clips/ with:
  - Zoomed-in, rock-steady ClipMind Laptop UI (Maya's 2-hour meeting query)
  - Zoomed-in, rock-steady ClipMind Mobile Phone UI (Marcus's Meta AI glasses food cart GPS query)
  - Zoomed-in, rock-steady ClipMind Mobile Phone UI (Leo's Instagram bait-hooking reel query)
  - High-level product architecture reveal + Signature Timeline Jump End Card
  - Locked v3 warm melodic score (no harsh drums, true 1.0s complete silence -> warm melodic drop)

Output: data/demo/clipmind_launch_final_v1.mp4
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfilt

from backend.config import DATA_DIR, get_ffmpeg_bin
from backend.demo.render_launch_video import (
    BG_CARD,
    BG_DARK,
    BG_LIGHT,
    BG_SUBTLE,
    BLUE_DEEP,
    BLUE_MID,
    BLUE_SOFT,
    BORDER,
    HEIGHT,
    INK,
    INK_LIGHT,
    INK_MUTED,
    WIDTH,
    clamp,
    draw_centered_text,
    draw_clipmind_logo,
    draw_rounded_card,
    draw_water_dot_lattice,
    ease_out,
    lerp,
    lerp_rgb,
    _font,
)


FPS = 30
CLIPS_DIR = DATA_DIR / "demo" / "clips"

F_HERO = _font(82, serif=True)
F_H1 = _font(54, serif=True)
F_H2 = _font(34, bold=True)
F_H3 = _font(28, bold=True)
F_BODY = _font(25)
F_SMALL = _font(20)
F_XS = _font(17)
F_MONO = _font(18, mono=True)
F_MONO_SM = _font(15, mono=True)
F_MONO_LG = _font(22, mono=True)


def _fit_image(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    im = im.convert("RGB")
    tw, th = size
    target_ar = tw / th
    src_ar = im.width / im.height
    if src_ar > target_ar:
        new_w = int(im.height * target_ar)
        left = (im.width - new_w) // 2
        im = im.crop((left, 0, left + new_w, im.height))
    else:
        new_h = int(im.width / target_ar)
        top = (im.height - new_h) // 2
        im = im.crop((0, top, im.width, top + new_h))
    return im.resize((tw, th), Image.Resampling.LANCZOS)


def _load_or_extract_still(still_path: Path, fallback_mp4: Path, frac: float, size: tuple[int, int]) -> Image.Image:
    if still_path.exists():
        with Image.open(still_path) as im:
            return _fit_image(im, size)
    with av.open(str(fallback_mp4)) as container:
        v = container.streams.video[0]
        frames = [f for f in container.decode(v)]
    idx = min(len(frames) - 1, max(0, int(len(frames) * frac)))
    return _fit_image(frames[idx].to_image(), size)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        if draw.textbbox((0, 0), test, font=font)[2] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _render_segment_to_mp4(
    out_mp4: Path,
    duration_sec: float,
    frame_fn,
) -> Path:
    ffmpeg = get_ffmpeg_bin()
    total = int(round(duration_sec * FPS))
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(total):
            lt = i / FPS
            img = frame_fn(lt, duration_sec)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
    finally:
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed rendering {out_mp4.name}")
    return out_mp4


def _normalize_live_clip(
    src_mp4: Path,
    out_mp4: Path,
    duration_sec: float,
    start_sec: float = 0.0,
    overlay_toast: str | None = None,
) -> Path:
    """Scale real 720p Flow clip cleanly to 1920x1080 @ 30fps (video-only for clean concat)."""
    ffmpeg = get_ffmpeg_bin()
    vf = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1"
    )
    if overlay_toast:
        # Clean subtle macOS-style toast via Pillow overlay PNG
        toast_png = out_mp4.with_suffix(".png")
        ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rounded_rectangle(
            [WIDTH - 580, 48, WIDTH - 52, 118],
            radius=18,
            fill=(18, 20, 26, 215),
            outline=(255, 255, 255, 45),
            width=2,
        )
        d.ellipse([WIDTH - 552, 74, WIDTH - 536, 90], fill=(96, 165, 250, 255))
        d.text((WIDTH - 518, 70), overlay_toast, font=F_MONO, fill=(245, 246, 250, 255))
        ov.save(toast_png)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_sec:.2f}",
            "-t",
            f"{duration_sec:.2f}",
            "-i",
            str(src_mp4),
            "-i",
            str(toast_png),
            "-filter_complex",
            f"[0:v]{vf}[bg];[bg][1:v]overlay=0:0:enable='gte(t,2.0)'[out]",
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
        ]
    else:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_sec:.2f}",
            "-t",
            f"{duration_sec:.2f}",
            "-i",
            str(src_mp4),
            "-vf",
            vf,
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
        ]
    subprocess.run(cmd, check=True)
    return out_mp4


# ----------------------------------------------------------------------
# Motion-Graphics UI Screen Renderers (Zoomed-In, Rock-Steady, Zero Clutter)
# ----------------------------------------------------------------------
def make_intro_frame(lt: float, dur: float) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_LIGHT)
    draw = ImageDraw.Draw(img)
    draw_water_dot_lattice(
        draw, lt, (WIDTH * 0.5, HEIGHT * 0.5), ripple_radius=lt * 220, ripple_strength=max(0.15, 1.0 - lt / 5.0)
    )
    p1 = ease_out(lt / 0.9)
    p2 = ease_out((lt - 1.5) / 0.9)
    draw_centered_text(
        draw, WIDTH / 2, 415 + (1 - p1) * 18,
        "Every day, you capture hours of video.",
        F_HERO, lerp_rgb(BG_LIGHT, INK, p1),
    )
    if lt > 1.4:
        draw_centered_text(
            draw, WIDTH / 2, 520 + (1 - p2) * 18,
            "Until you need one second of it.",
            F_HERO, lerp_rgb(BG_LIGHT, BLUE_DEEP, p2),
        )
    return img


def make_laptop_meeting_ui(still_meeting: Image.Image):
    """Full zoomed-in, rock-steady ClipMind Laptop Screen (NO sidebar, NO video list)."""
    q_full = "Find the moment in today's 2-hour meeting where David talked about the checkout design change"

    def _frame(lt: float, dur: float) -> Image.Image:
        img = Image.new("RGB", (WIDTH, HEIGHT), (236, 235, 230))
        draw = ImageDraw.Draw(img)

        # Clean zoomed-in macOS browser frame filling almost the entire 1080p canvas
        wx0, wy0, wx1, wy1 = 70, 42, 1850, 1038
        draw.rounded_rectangle([wx0, wy0, wx1, wy1], radius=24, fill=BG_LIGHT, outline=BORDER, width=2)
        # Subtle window chrome bar
        draw.rounded_rectangle([wx0, wy0, wx1, wy0 + 54], radius=24, fill=BG_SUBTLE)
        draw.rectangle([wx0, wy0 + 30, wx1, wy0 + 54], fill=BG_SUBTLE)
        draw.line([(wx0, wy0 + 54), (wx1, wy0 + 54)], fill=BORDER, width=2)
        for i, col in enumerate([(235, 95, 87), (245, 189, 79), (98, 197, 84)]):
            draw.ellipse([wx0 + 24 + i * 24, wy0 + 20, wx0 + 38 + i * 24, wy0 + 34], fill=col)
        draw_clipmind_logo(draw, wx0 + 145, wy0 + 27, 24, dark=False)
        draw.text((wx0 + 166, wy0 + 16), "ClipMind", font=F_SMALL, fill=INK)
        draw.text((wx1 - 310, wy0 + 18), "Meeting · 2h 14m 08s", font=F_MONO_SM, fill=INK_MUTED)

        # Subtle top water dots inside window
        draw_water_dot_lattice(draw, lt, (WIDTH * 0.5, 220), ripple_radius=lt * 120, ripple_strength=0.35, y_max=340)

        # Stage 1 (0.0 – 3.4s): Typing the query
        # Stage 2 (3.4 – 5.4s): Searching / Thinking state (~2 seconds)
        # Stage 3 (5.4 – 11.5s): Exact frame + 1:42:18 timestamp jump + grounded answer
        typed_n = int(clamp((lt - 0.35) / 2.8) * len(q_full))
        q_text = q_full[:typed_n] + ("|" if (lt < 3.4 and int(lt * 3.5) % 2 == 0) else "")

        # Composer box (shifts cleanly upward once result appears)
        shift = ease_out((lt - 5.2) / 0.55) if lt >= 5.2 else 0.0
        comp_y = lerp(330, 130, shift)
        cx0, cx1 = 180, 1740

        if shift < 0.85:
            alpha_h = 1.0 - shift
            draw_centered_text(
                draw, WIDTH / 2, 220 - shift * 40,
                "What moment are you looking for?",
                F_H1, lerp_rgb(BG_LIGHT, INK, alpha_h),
            )

        draw.rounded_rectangle(
            [cx0, comp_y, cx1, comp_y + 92],
            radius=20,
            fill=BG_CARD,
            outline=BLUE_DEEP if lt > 0.3 else BORDER,
            width=2,
        )
        draw.text((cx0 + 28, comp_y + 30), q_text, font=F_BODY, fill=INK)
        draw.rounded_rectangle([cx1 - 74, comp_y + 18, cx1 - 18, comp_y + 74], radius=14, fill=BLUE_DEEP)
        draw.text((cx1 - 56, comp_y + 28), "↑", font=F_H2, fill=(255, 255, 255))

        # Searching pulse (3.4s – 5.4s)
        if 3.4 <= lt < 5.4:
            st = lt - 3.4
            dots_str = "." * (int(st * 3) % 4)
            draw.rounded_rectangle([cx0, comp_y + 122, cx0 + 620, comp_y + 178], radius=14, fill=BLUE_SOFT)
            # Animated blue spinner dot
            angle = st * 6.0
            sx = cx0 + 34 + math.cos(angle) * 6
            sy = comp_y + 150 + math.sin(angle) * 6
            draw.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], fill=BLUE_DEEP)
            draw.text(
                (cx0 + 58, comp_y + 138),
                f"Searching 2h 14m meeting · 3-Way RRF + Muse Ember{dots_str}",
                font=F_MONO_SM,
                fill=BLUE_DEEP,
            )

        # Result view (5.4s+)
        if lt >= 5.4:
            pr = ease_out((lt - 5.4) / 0.6)
            ry = (1 - pr) * 20
            # Left: Zoomed-in exact meeting frame + precision scrubber
            vx0, vy0, vx1, vy1 = 180, 260 + ry, 1140, 965 + ry
            draw.rounded_rectangle([vx0, vy0, vx1, vy1], radius=22, fill=BG_CARD, outline=BORDER, width=2)
            draw.text((vx0 + 28, vy0 + 22), "Product_Design_Review.mp4", font=F_SMALL, fill=INK)
            draw.text((vx1 - 245, vy0 + 24), "1:42:18 – 1:43:04", font=F_MONO_SM, fill=BLUE_DEEP)
            # Video frame
            img.paste(still_meeting, (vx0 + 24, int(vy0 + 64)))
            # Highlight badge
            draw.rounded_rectangle([vx0 + 42, vy0 + 82, vx0 + 335, vy0 + 122], radius=10, fill=BLUE_DEEP)
            draw.text((vx0 + 58, vy0 + 92), "EXACT MATCH  ·  1:42:18", font=F_MONO_SM, fill=(255, 255, 255))
            # Scrubber bar with highlighted blue window at 76%
            by = vy1 - 74
            draw.rounded_rectangle([vx0 + 28, by, vx1 - 28, by + 12], radius=6, fill=(224, 222, 215))
            draw.rounded_rectangle([vx0 + 680, by, vx0 + 742, by + 12], radius=6, fill=BLUE_DEEP)
            px = lerp(vx0 + 682, vx0 + 740, clamp((lt - 5.8) / 5.2))
            draw.ellipse([px - 9, by - 4, px + 9, by + 16], fill=INK)
            draw.text((vx0 + 28, by + 24), "1:42:18 / 2:14:08   ·   Click to play exact moment", font=F_MONO_SM, fill=INK_MUTED)

            # Right: Clean Grounded Answer Card
            ax0, ay0, ax1, ay1 = 1175, 260 + ry, 1740, 965 + ry
            draw.rounded_rectangle([ax0, ay0, ax1, ay1], radius=22, fill=BG_CARD, outline=BORDER, width=2)
            draw.text((ax0 + 32, ay0 + 30), "ANSWER", font=F_MONO_SM, fill=BLUE_DEEP)
            ans = (
                "At 1:42:18, David asked to increase the checkout CTA padding to 16px "
                "and move the promo code input below the order total so mobile users "
                "don't scroll past the Pay button."
            )
            for i, ln in enumerate(_wrap_text(draw, ans, F_BODY, 500)):
                draw.text((ax0 + 32, ay0 + 72 + i * 38), ln, font=F_BODY, fill=INK)

            # Key Details box
            draw.rounded_rectangle([ax0 + 32, ay0 + 360, ax1 - 32, ay1 - 36], radius=16, fill=BG_LIGHT, outline=BORDER)
            draw.text((ax0 + 54, ay0 + 384), "KEY DETAILS", font=F_MONO_SM, fill=BLUE_DEEP)
            bullets = [
                "•  Speaker: David (PM) at 1:42:18",
                "•  Checkout CTA padding → 16px",
                "•  Move promo field below subtotal",
                "•  Target: Friday release freeze",
            ]
            for i, b in enumerate(bullets):
                draw.text((ax0 + 54, ay0 + 428 + i * 44), b, font=F_SMALL, fill=INK_MUTED)

        return img

    return _frame


def make_phone_ui_scene(
    *,
    query_text: str,
    searching_label: str,
    badge_text: str,
    result_title: str,
    still_img: Image.Image,
    detail_lines: list[str],
    footer_pill: str,
    show_map_pin: bool = False,
):
    """Full zoomed-in, rock-steady ClipMind Mobile Phone UI centered on a clean studio backdrop (NO video list)."""

    def _frame(lt: float, dur: float) -> Image.Image:
        img = Image.new("RGB", (WIDTH, HEIGHT), (242, 241, 236))
        draw = ImageDraw.Draw(img)
        draw_water_dot_lattice(draw, lt, (WIDTH * 0.5, HEIGHT * 0.5), ripple_radius=lt * 130, ripple_strength=0.4)

        # Zoomed-in sleek iPhone chassis (640 x 1010 centered for crystal-clear 1080p legibility)
        px0, py0, px1, py1 = 640, 35, 1280, 1045
        # Soft studio shadow
        draw.rounded_rectangle([px0 + 10, py0 + 18, px1 + 10, py1 + 22], radius=58, fill=(215, 213, 206))
        # Dark titanium bezel
        draw.rounded_rectangle([px0, py0, px1, py1], radius=56, fill=(24, 26, 32))
        # Inner alabaster screen
        sx0, sy0, sx1, sy1 = px0 + 14, py0 + 14, px1 - 14, py1 - 14
        draw.rounded_rectangle([sx0, sy0, sx1, sy1], radius=44, fill=BG_LIGHT)
        # Dynamic Island notch
        draw.rounded_rectangle([WIDTH // 2 - 58, sy0 + 14, WIDTH // 2 + 58, sy0 + 38], radius=12, fill=(18, 20, 24))

        # App top header inside phone
        draw_clipmind_logo(draw, sx0 + 42, sy0 + 76, 26, dark=False)
        draw.text((sx0 + 64, sy0 + 63), "ClipMind", font=F_H3, fill=INK)
        draw.text((sx1 - 155, sy0 + 70), "MOBILE", font=F_MONO_SM, fill=INK_LIGHT)
        draw.line([(sx0 + 24, sy0 + 108), (sx1 - 24, sy0 + 108)], fill=BORDER, width=2)

        # Query typing box
        typed_n = int(clamp((lt - 0.35) / 2.8) * len(query_text))
        q_shown = query_text[:typed_n] + ("|" if (lt < 3.4 and int(lt * 3.5) % 2 == 0) else "")
        q_lines = _wrap_text(draw, q_shown or "Ask ClipMind...", F_SMALL, 500)

        qx0, qy0, qx1, qy1 = sx0 + 24, sy0 + 128, sx1 - 24, sy0 + 236
        draw.rounded_rectangle([qx0, qy0, qx1, qy1], radius=18, fill=BG_CARD, outline=BLUE_DEEP, width=2)
        for i, ln in enumerate(q_lines[:3]):
            draw.text((qx0 + 20, qy0 + 18 + i * 28), ln, font=F_SMALL, fill=INK)

        # Searching state (3.4s – 5.2s)
        if 3.4 <= lt < 5.2:
            st = lt - 3.4
            dots = "." * (int(st * 3) % 4)
            draw.rounded_rectangle([qx0, qy1 + 22, qx1, qy1 + 78], radius=14, fill=BLUE_SOFT)
            draw.text((qx0 + 22, qy1 + 40), f"{searching_label}{dots}", font=F_MONO_SM, fill=BLUE_DEEP)

        # Result view (5.2s+)
        if lt >= 5.2:
            pr = ease_out((lt - 5.2) / 0.55)
            ry = (1 - pr) * 18
            ry0 = qy1 + 22 + ry

            # Badge + Title
            draw.rounded_rectangle([qx0, ry0, qx0 + 360, ry0 + 34], radius=10, fill=BLUE_SOFT)
            draw.text((qx0 + 14, ry0 + 8), badge_text, font=F_MONO_SM, fill=BLUE_DEEP)

            # Captured real video frame inside phone
            fy0 = ry0 + 48
            img.paste(still_img, (qx0, int(fy0)))
            draw.rounded_rectangle([qx0, fy0, qx0 + still_img.width, fy0 + still_img.height], radius=16, outline=BORDER, width=2)

            # Optional crisp GPS Mini-Map card (for Marcus) OR Step Card (for Leo)
            cy0 = fy0 + still_img.height + 18
            if show_map_pin:
                mx0, my0, mx1, my1 = qx0, cy0, qx1, cy0 + 190
                draw.rounded_rectangle([mx0, my0, mx1, my1], radius=16, fill=(232, 238, 230), outline=BORDER, width=2)
                draw.rounded_rectangle([mx0 + 24, my0 + 20, mx0 + 240, my0 + 95], radius=12, fill=(210, 224, 208))
                draw.rounded_rectangle([mx0 + 280, my0 + 25, mx1 - 24, my0 + 120], radius=12, fill=(210, 224, 208))
                draw.line([(mx0 + 14, my0 + 110), (mx1 - 14, my0 + 110)], fill=(255, 255, 255), width=10)
                draw.line([(mx0 + 260, my0 + 12), (mx0 + 260, my1 - 12)], fill=(255, 255, 255), width=10)
                # Pulsing deep-blue GPS pin
                pin_x, pin_y = mx0 + 395, my0 + 78
                pulse = (lt * 1.4) % 1.0
                rad = 12 + pulse * 36
                draw.ellipse([pin_x - rad, pin_y - rad, pin_x + rad, pin_y + rad], outline=lerp_rgb(BLUE_MID, (210, 224, 208), pulse), width=3)
                draw.ellipse([pin_x - 11, pin_y - 11, pin_x + 11, pin_y + 11], fill=BLUE_DEEP, outline=(255, 255, 255), width=3)
                draw.rounded_rectangle([mx0 + 16, my1 - 46, mx1 - 16, my1 - 12], radius=8, fill=(255, 255, 255))
                draw.text((mx0 + 28, my1 - 38), "Conservatory East Path · 40.7726, -73.9712", font=F_MONO_SM, fill=BLUE_DEEP)
                ty0 = my1 + 16
            else:
                ty0 = cy0

            draw.text((qx0 + 4, ty0), result_title, font=F_H3, fill=INK)
            for i, ln in enumerate(detail_lines):
                draw.text((qx0 + 4, ty0 + 38 + i * 30), ln, font=F_XS, fill=INK_MUTED)

            # Bottom action pill
            draw.rounded_rectangle([qx0, sy1 - 74, qx1, sy1 - 24], radius=14, fill=BLUE_DEEP)
            draw_centered_text(draw, WIDTH / 2, sy1 - 59, footer_pill, F_MONO_SM, (255, 255, 255))

        return img

    return _frame


def make_architecture_frame(lt: float, dur: float) -> Image.Image:
    """High-level product reveal after the 1.0s silence + warm melodic beat drop."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw_water_dot_lattice(draw, lt, (WIDTH * 0.5, 260), ripple_radius=lt * 170, ripple_strength=0.65, dark=True, y_max=560)

    draw_centered_text(draw, WIDTH / 2, 92, "LAPTOP  ·  PHONE  ·  META AI GLASSES", F_MONO, (147, 197, 253))
    draw_centered_text(draw, WIDTH / 2, 138, "One private memory across every screen.", F_H1, (245, 246, 250))

    cards = [
        ("01", "Pure-Algorithmic RRF", "FTS5 BM25 + Char TF-IDF\n+ Fuzzy Entity Graph + HSV\nwith ZERO external models.", "LOCAL  ·  <70ms"),
        ("02", "Meta Muse Ember 1.0", "Native video + audio\nreasoning via Responses API.\n$0.22 per hour of video.", "NATIVE VIDEO + AUDIO"),
        ("03", "4-Tool Agentic Recall", "3-Way RRF + Entity Graph\n+ coarse-to-fine re-watch\nwith VTree cache.", "HARD CAP  ·  $8.50"),
    ]
    for i, (num, title, desc, badge) in enumerate(cards):
        p = ease_out((lt - i * 0.25) / 0.65)
        cx0 = 120 + i * 575
        cy0 = 285 + (1 - p) * 28
        cx1, cy1 = cx0 + 530, cy0 + 465
        draw.rounded_rectangle(
            [cx0, cy0, cx1, cy1],
            radius=26,
            fill=(26, 30, 40),
            outline=(59, 130, 246) if i == 1 else (52, 58, 74),
            width=2,
        )
        draw.text((cx0 + 38, cy0 + 36), num, font=F_MONO_LG, fill=(96, 165, 250))
        draw.text((cx0 + 38, cy0 + 88), title, font=F_H2, fill=(255, 255, 255))
        for li, line in enumerate(desc.splitlines()):
            draw.text((cx0 + 38, cy0 + 162 + li * 42), line, font=F_BODY, fill=(182, 190, 206))
        draw.rounded_rectangle([cx0 + 38, cy1 - 76, cx1 - 38, cy1 - 30], radius=12, fill=(30, 58, 138))
        draw.text((cx0 + 58, cy1 - 63), badge, font=F_MONO_SM, fill=(219, 234, 254))

    draw_centered_text(
        draw, WIDTH / 2, 835,
        "Install like a browser extension  ·  Private local SQLite  ·  Live Lens & Evidence Supercuts",
        F_BODY, (175, 185, 205),
    )
    return img


def make_end_card_frame(lt: float, dur: float) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_LIGHT)
    draw = ImageDraw.Draw(img)
    draw_water_dot_lattice(
        draw, lt, (WIDTH * 0.5, HEIGHT * 0.5), ripple_radius=lt * 175, ripple_strength=max(0.15, 1.0 - lt / 6.5)
    )
    p = ease_out(lt / 1.1)
    p_sub = ease_out((lt - 0.8) / 1.0)
    draw_clipmind_logo(draw, WIDTH / 2, 355 + (1 - p) * 14, 102, dark=False, fade=p)
    draw_centered_text(draw, WIDTH / 2, 428 + (1 - p) * 18, "ClipMind", _font(118, serif=True), lerp_rgb(BG_LIGHT, INK, p))
    draw_centered_text(
        draw, WIDTH / 2, 585 + (1 - p_sub) * 14,
        "Remember everything you’ve seen.",
        F_H2, lerp_rgb(BG_LIGHT, INK_MUTED, p_sub),
    )
    draw_centered_text(
        draw, WIDTH / 2, 652 + (1 - p_sub) * 12,
        "BUILT WITH META MUSE EMBER 1.0   ·   LOCAL-FIRST MULTIMODAL MEMORY",
        F_MONO, lerp_rgb(BG_LIGHT, BLUE_DEEP, p_sub),
    )
    return img


# ----------------------------------------------------------------------
# Locked v3 Warm Melodic Score — Re-Timed so 1.0s Silence -> Drop hits at exact Reveal!
# ----------------------------------------------------------------------
def synthesize_timed_score(out_wav: Path, total_sec: float, drop_sec: float, sr: int = 44100) -> Path:
    n_samples = int(total_sec * sr)
    t = np.linspace(0.0, total_sec, n_samples, endpoint=False)
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    chords = [
        [146.83, 220.00, 277.18, 329.63, 369.99],  # Dmaj9
        [123.47, 185.00, 246.94, 277.18, 369.99],  # Bm9
        [98.00, 196.00, 246.94, 293.66, 369.99],   # Gmaj7
        [110.00, 220.00, 277.18, 329.63, 440.00],  # Aadd9
    ]
    bass_roots = [73.42, 61.74, 49.00, 55.00]
    bar_sec = 2.25
    beat_sec = bar_sec / 4.0

    # Schedule bars before silence and starting cleanly AT drop_sec
    bar_starts: list[tuple[float, bool]] = []
    cur = 0.0
    while cur < drop_sec - 1.2:
        bar_starts.append((cur, False))
        cur += bar_sec
    cur = drop_sec
    while cur < total_sec - 1.5:
        bar_starts.append((cur, True))
        cur += bar_sec

    for b_idx, (start_s, is_post_drop) in enumerate(bar_starts):
        chord = chords[b_idx % len(chords)]
        root = bass_roots[b_idx % len(bass_roots)]
        i0 = int(start_s * sr)
        dur = min(bar_sec * 1.15, total_sec - start_s)
        n = int(dur * sr)
        if n <= 0:
            continue
        lt = np.linspace(0.0, dur, n, endpoint=False)

        in_drop = is_post_drop and start_s < total_sec - 6.0
        env_piano = (1.0 - np.exp(-lt * 26.0)) * np.exp(-lt * 1.05)
        env_pad = np.sin(np.pi * np.clip(lt / dur, 0, 1)) ** 1.35

        seg_l = np.zeros(n)
        seg_r = np.zeros(n)

        for idx, freq in enumerate(chord):
            w_l = np.sin(2 * np.pi * freq * lt) + 0.14 * np.sin(2 * np.pi * freq * 2 * lt) * np.exp(-lt * 3.0)
            w_r = np.sin(2 * np.pi * (freq * 1.0016) * lt) + 0.14 * np.sin(2 * np.pi * freq * 2 * lt) * np.exp(-lt * 3.0)
            p_amp = (0.085 if idx == 0 else 0.052) * (1.15 if in_drop else 0.90)
            pad_amp = 0.050 if in_drop else 0.024
            seg_l += w_l * env_piano * p_amp + np.sin(2 * np.pi * freq * lt) * env_pad * pad_amp
            seg_r += w_r * env_piano * p_amp + np.sin(2 * np.pi * freq * 1.0022 * lt) * env_pad * pad_amp

        if not is_post_drop and start_s >= 6.0:
            for b in range(4):
                bi0 = int(b * beat_sec * sr)
                bn = min(int(0.55 * sr), n - bi0)
                if bn > 0:
                    blt = np.linspace(0.0, bn / sr, bn, endpoint=False)
                    f_note = chord[(b + 1) % len(chord)] * 2.0
                    note = np.sin(2 * np.pi * f_note * blt) * (1.0 - np.exp(-blt * 55.0)) * np.exp(-blt * 6.5) * 0.04
                    pan = 0.38 if b % 2 == 0 else 0.62
                    seg_l[bi0 : bi0 + bn] += note * (1.0 - pan)
                    seg_r[bi0 : bi0 + bn] += note * pan

        if in_drop:
            beat_phase = (lt % beat_sec) / beat_sec
            sidechain = 0.35 + 0.65 * (1.0 - np.exp(-beat_phase * 5.5))
            sub = (
                np.sin(2 * np.pi * root * lt) * 0.16
                + np.sin(2 * np.pi * (root * 2.0) * lt) * 0.045
            ) * sidechain * env_pad
            seg_l += sub
            seg_r += sub

            for b in (0, 2):
                bi0 = int(b * beat_sec * sr)
                bn = min(int(0.22 * sr), n - bi0)
                if bn > 0:
                    blt = np.linspace(0.0, bn / sr, bn, endpoint=False)
                    thump_f = 46.0 + 36.0 * np.exp(-blt * 22.0)
                    thump = np.sin(2 * np.pi * thump_f * blt) * (1.0 - np.exp(-blt * 70.0)) * np.exp(-blt * 11.0) * 0.16
                    seg_l[bi0 : bi0 + bn] += thump
                    seg_r[bi0 : bi0 + bn] += thump

            for step, note_idx in enumerate([1, 2, 3, 4, 3, 2, 4, 2]):
                si0 = int((step * beat_sec * 0.5) * sr)
                sn = min(int(0.42 * sr), n - si0)
                if sn > 0:
                    slt = np.linspace(0.0, sn / sr, sn, endpoint=False)
                    f_m = chord[note_idx % len(chord)] * 2.0
                    m_env = (1.0 - np.exp(-slt * 60.0)) * np.exp(-slt * 7.5)
                    mel = np.sin(2 * np.pi * f_m * slt) * m_env * 0.052
                    pan = 0.32 + (step % 4) * 0.12
                    seg_l[si0 : si0 + sn] += mel * (1.0 - pan)
                    seg_r[si0 : si0 + sn] += mel * pan

            high_pad = np.sin(2 * np.pi * (chord[2] * 2.0) * lt) * env_pad * sidechain * 0.025
            seg_l += high_pad * 0.9
            seg_r += high_pad * 1.1

        left[i0 : i0 + n] += seg_l
        right[i0 : i0 + n] += seg_r

    # Enforce TRUE 1.0-second COMPLETE SILENCE right before drop_sec
    mask = np.ones(n_samples, dtype=np.float64)
    s0 = int((drop_sec - 1.15) * sr)
    s1 = int((drop_sec - 1.00) * sr)
    s2 = int(drop_sec * sr)
    s3 = int((drop_sec + 0.03) * sr)
    mask[s0:s1] = np.linspace(1.0, 0.0, s1 - s0)
    mask[s1:s2] = 0.0
    mask[s2:s3] = np.linspace(0.0, 1.0, s3 - s2)
    left *= mask
    right *= mask

    sos = butter(4, 3200.0, btype="low", fs=sr, output="sos")
    left = sosfilt(sos, left)
    right = sosfilt(sos, right)

    env = np.clip(t / 1.8, 0.0, 1.0) * np.clip((total_sec - t) / 3.8, 0.0, 1.0)
    left = np.tanh(left * env * 1.15) * 0.74
    right = np.tanh(right * env * 1.15) * 0.74

    stereo = np.empty((n_samples, 2), dtype=np.int16)
    stereo[:, 0] = (left * 32767).astype(np.int16)
    stereo[:, 1] = (right * 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return out_wav


def make_code_walkthrough_frame(lt: float, dur: float) -> Image.Image:
    """18-second (3x6s) clean dark-editor spotlight showing the actual code & architecture built on Muse Ember."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw_water_dot_lattice(draw, lt + 5.0, (WIDTH * 0.5, HEIGHT * 0.45), ripple_radius=420, ripple_strength=0.22, dark=True)

    slides = [
        {
            "step": "01 / 03  ·  DUAL-CHANNEL MULTIMODAL INGESTION",
            "title": "Native Video + Audio on Meta Muse Ember 1.0",
            "file": "backend/model_client.py  +  backend/ingest/indexer.py",
            "bullets": [
                "Sends 15-30s MP4 chunks (video + AAC audio) natively via Responses API",
                "Extracts summary, OCR, spoken quotes, audio cues, entities & open loops in 1 pass",
                "8-way concurrent Ember indexing + $0 classical HSV+spatial keyframe index",
            ],
            "code": [
                "response = client.responses.create(",
                '    model="muse-ember-1.0",',
                '    reasoning={"effort": effort},',
                '    input=[{"role": "user", "content": [',
                '        {"type": "input_video", "video_url": data_url},',
                '        {"type": "input_text",  "text": CLIP_INDEX_PROMPT},',
                "    ]}],",
                ")",
            ],
        },
        {
            "step": "02 / 03  ·  3-WAY HYBRID RETRIEVAL (RRF + MAXSIM)",
            "title": "Sub-80ms Parallel Fusion Across Hours of Footage",
            "file": "backend/retrieval/hybrid_search.py",
            "bullets": [
                "SQLite FTS5 BM25 for exact OCR, brands, prices, and spoken quotes",
                "Word + char 3-gram TF-IDF cosine similarity (typo-tolerant, zero external ML)",
                "Fuzzy Entity Graph + classical 64-D HSV keyframes -> best_frame_ts (100% R@5)",
            ],
            "code": [
                "with ThreadPoolExecutor(max_workers=3) as pool:",
                "    fts_hits = pool.submit(_fts_search, query)",
                "    txt_hits = pool.submit(_tfidf_ngram_search, query)",
                "    ent_hits = pool.submit(_entity_fuzzy_search, query)",
                "",
                "# Weighted Reciprocal Rank Fusion + classical HSV best_frame_ts",
                "score = w_fts/(k+r_fts) + w_txt/(k+r_txt) + w_ent/(k+r_ent)",
            ],
        },
        {
            "step": "03 / 03  ·  4-TOOL AGENT + VTREE WRITE-BACK",
            "title": "Coarse-to-Fine Verification & Typed Action Cards",
            "file": "backend/retrieval/agent.py  +  backend/retrieval/supercut.py",
            "bullets": [
                "Muse Ember 1.0 orchestrates search_clips, search_entities & inspect_moment",
                "Re-opens full-res cold-store MP4s on demand for fine OCR / visual verification",
                "update_memory caches verified facts into SQLite + compiles MP4 Evidence Supercuts",
            ],
            "code": [
                "AGENT_TOOLS = [",
                '    "search_clips",     # 3-way algorithmic RRF (zero external ML)',
                '    "search_entities",  # cross-video entity graph synthesis',
                '    "inspect_moment",   # full-res cold-store deep visual check',
                '    "update_memory",    # VTree write-back cache to SQLite',
                "]",
            ],
        },
    ]

    idx = min(2, int(lt // 6.0))
    local_t = lt - idx * 6.0
    p = ease_out(local_t / 0.55)
    s = slides[idx]

    # Top pill + headline
    draw_centered_text(draw, WIDTH / 2, 108, s["step"], F_MONO, (96, 165, 250))
    draw_centered_text(draw, WIDTH / 2, 168 + (1 - p) * 14, s["title"], F_H1, INK_LIGHT)

    # Left: Key Architectural Points card
    draw_rounded_card(draw, (110, 260, 910, 920), radius=24, fill=(22, 26, 36), outline=(52, 62, 82), width=2)
    draw.text((156, 304), "HOW IT WORKS", font=F_MONO, fill=(96, 165, 250))
    y = 376
    for bi, b in enumerate(s["bullets"]):
        bp = ease_out((local_t - 0.35 - bi * 0.35) / 0.45)
        if bp > 0.02:
            draw.ellipse([156, y + 10, 170, y + 24], fill=(59, 130, 246))
            for line in _wrap_text(draw, b, F_BODY, 680):
                draw.text((192, y), line, font=F_BODY, fill=(236, 238, 244))
                y += 38
            y += 34

    # Right: Real Code Editor card
    draw_rounded_card(draw, (950, 260, 1810, 920), radius=24, fill=(14, 17, 24), outline=(52, 62, 82), width=2)
    # Editor header bar
    draw.rounded_rectangle([950, 260, 1810, 322], radius=24, fill=(24, 29, 40))
    draw.rectangle([950, 300, 1810, 322], fill=(24, 29, 40))
    for ci, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse([980 + ci * 22, 284, 992 + ci * 22, 296], fill=col)
    draw.text((1060, 281), s["file"], font=F_MONO_SM, fill=(168, 178, 198))

    cy = 368
    for li, line in enumerate(s["code"]):
        lp = ease_out((local_t - 0.25 - li * 0.14) / 0.35)
        if lp > 0.02:
            col = (134, 239, 172) if "#" in line else ((147, 197, 253) if '"' in line else (229, 231, 235))
            draw.text((986, cy), line, font=F_MONO, fill=col)
            cy += 48

    # Progress dots at bottom
    for di in range(3):
        cx = WIDTH // 2 + (di - 1) * 28
        draw.ellipse([cx - 6, 985, cx + 6, 997], fill=(59, 130, 246) if di == idx else (58, 66, 84))
    return img


def assemble_film(out_path: Path | None = None) -> Path:
    out_mp4 = out_path or (DATA_DIR / "demo" / "clipmind_launch_final_v5.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()

    # Load authentic POV / Screen-Capture stills for inside ClipMind's UI
    stills_dir = CLIPS_DIR / "ui_stills"
    still_meeting = _load_or_extract_still(
        stills_dir / "ui_still_meeting.jpg", CLIPS_DIR / "s04_office_meeting.mp4", 0.35, (912, 513)
    )
    still_park = _load_or_extract_still(
        stills_dir / "ui_still_park_pov.jpg", CLIPS_DIR / "s02_park_run.mp4", 0.55, (564, 240)
    )
    still_lake = _load_or_extract_still(
        stills_dir / "ui_still_bait_reel.jpg", CLIPS_DIR / "s11_lake_fishing.mp4", 0.45, (564, 285)
    )

    with tempfile.TemporaryDirectory(prefix="clipmind_final_") as tmpdir:
        tmp = Path(tmpdir)
        parts: list[tuple[Path, float]] = []

        print("1/6 Rendering intro & Maya's laptop UI...", flush=True)
        parts.append((_render_segment_to_mp4(tmp / "01_intro.mp4", 4.5, make_intro_frame), 4.5))
        parts.append((_normalize_live_clip(CLIPS_DIR / "s01_lake_scroll.mp4", tmp / "02_lake.mp4", 5.5), 5.5))
        parts.append((_normalize_live_clip(CLIPS_DIR / "s02_park_run.mp4", tmp / "03_park_run.mp4", 6.0), 6.0))
        parts.append((
            _normalize_live_clip(
                CLIPS_DIR / "s04_office_meeting.mp4",
                tmp / "04_office.mp4",
                6.0,
                overlay_toast="Recording saved  ·  2h 14m 08s",
            ),
            6.0,
        ))
        real_maya = CLIPS_DIR / "real_ui_maya.mp4"
        if real_maya.exists():
            parts.append((_normalize_live_clip(real_maya, tmp / "05_ui_maya.mp4", 11.5), 11.5))
        else:
            parts.append((_render_segment_to_mp4(tmp / "05_ui_maya.mp4", 11.5, make_laptop_meeting_ui(still_meeting)), 11.5))
        parts.append((_normalize_live_clip(CLIPS_DIR / "s07_maya_smile.mp4", tmp / "06_maya_smile.mp4", 5.5), 5.5))

        print("2/6 Rendering Marcus's Central Park + Meta Glasses real phone UI...", flush=True)
        parts.append((_normalize_live_clip(CLIPS_DIR / "s08_park_search.mp4", tmp / "07_park_search.mp4", 5.5), 5.5))
        real_marcus = CLIPS_DIR / "real_ui_marcus.mp4"
        if real_marcus.exists():
            parts.append((_normalize_live_clip(real_marcus, tmp / "08_ui_marcus.mp4", 11.0), 11.0))
        else:
            parts.append((
                _render_segment_to_mp4(
                    tmp / "08_ui_marcus.mp4",
                    11.0,
                    make_phone_ui_scene(
                        query_text="Where did my Meta AI glasses capture that red food cart in the park a few days ago?",
                        searching_label="Scanning Meta Glasses POV · Algorithmic RRF 48ms",
                        badge_text="META AI GLASSES  ·  YESTERDAY 08:19",
                        result_title="Found on the other side",
                        still_img=still_park,
                        detail_lines=[
                            "Captured for 2.4s near Conservatory East Path.",
                            "Exact GPS pin logged from your morning run.",
                        ],
                        footer_pill="OPEN DIRECTIONS  ·  120m EAST",
                        show_map_pin=True,
                    ),
                ),
                11.0,
            ))
        parts.append((_normalize_live_clip(CLIPS_DIR / "s10_food_cart.mp4", tmp / "09_food_cart.mp4", 5.5), 5.5))

        print("3/6 Rendering Leo's lakeside Instagram reel real phone UI...", flush=True)
        real_leo = CLIPS_DIR / "real_ui_leo.mp4"
        if real_leo.exists():
            parts.append((_normalize_live_clip(real_leo, tmp / "10_ui_leo.mp4", 11.0), 11.0))
        else:
            parts.append((
                _render_segment_to_mp4(
                    tmp / "10_ui_leo.mp4",
                    11.0,
                    make_phone_ui_scene(
                        query_text="That Instagram reel I watched last night showing a bait hooking technique for bass",
                        searching_label="Searching last night's Instagram scrolls",
                        badge_text="INSTAGRAM REEL  ·  LAST NIGHT 21:44",
                        result_title="Texas-Rig Soft Bait (No-Slip)",
                        still_img=still_lake,
                        detail_lines=[
                            "1. Insert hook 1/4 in into nose of soft bait",
                            "2. Bring point out side & slide up to eye",
                            "3. Rotate 180° and skin-hook point flush",
                            "4. Pull taut so lure swims straight",
                        ],
                        footer_pill="OPEN ORIGINAL REEL  ·  0:14 – 0:29",
                        show_map_pin=False,
                    ),
                ),
                11.0,
            ))
        parts.append((_normalize_live_clip(CLIPS_DIR / "s11_lake_fishing.mp4", tmp / "11_lake_fishing.mp4", 6.0), 6.0))

        # Exact timestamp where the 1.0s silence finishes and the warm melodic beat drop hits!
        drop_sec = sum(d for _, d in parts)

        print(f"4/6 Rendering architecture reveal, live app walkthrough & code spotlight (beat drop @ {drop_sec:.1f}s)...", flush=True)
        parts.append((_render_segment_to_mp4(tmp / "12_arch.mp4", 7.0, make_architecture_frame), 7.0))
        live_wt = CLIPS_DIR / "real_live_walkthrough.mp4"
        if live_wt.exists():
            parts.append((_normalize_live_clip(live_wt, tmp / "12b_live_wt.mp4", 21.5), 21.5))
        parts.append((_render_segment_to_mp4(tmp / "12c_code.mp4", 18.0, make_code_walkthrough_frame), 18.0))
        parts.append((_render_segment_to_mp4(tmp / "13_end.mp4", 6.5, make_end_card_frame), 6.5))

        total_sec = sum(d for _, d in parts)
        print(f"5/6 Synthesizing locked v3 score ({total_sec:.1f}s, 1.0s silence -> drop @ {drop_sec:.1f}s)...", flush=True)
        score_wav = synthesize_timed_score(tmp / "score.wav", total_sec=total_sec, drop_sec=drop_sec)

        print("6/6 Concatenating all 13 scenes + muxing stereo score...", flush=True)
        concat_txt = tmp / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p, _ in parts),
            encoding="utf-8",
        )
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-i",
                str(score_wav),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
        )

    print(f"DONE: {out_mp4} ({total_sec:.1f}s, {out_mp4.stat().st_size / 1024 / 1024:.2f} MB)")
    return out_mp4


if __name__ == "__main__":
    assemble_film()
