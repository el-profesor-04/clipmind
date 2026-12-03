"""Programmatic 1080p 30fps Motion-Graphics Product Launch Video Generator (Draft v1).

Renders a complete 60-second Apple/Notion/Meta-Muse-inspired motion graphics launch film
with procedural studio background score (felt piano + warm pad + muted pulse + water-drop chimes),
interactive water-surface dot ripples, animated ClipMind UI typing/jumping scenes,
GPS MapPin reveal, device sync splines, 3-stage architecture cards, and signature end card.

Output: data/demo/clipmind_launch_draft_v1.mp4
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.config import DATA_DIR, get_ffmpeg_bin


WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION_SEC = 60.0
TOTAL_FRAMES = int(FPS * DURATION_SEC)

# Refined Claude / Notion + Deep Royal Blue palette
BG_LIGHT = (250, 249, 247)      # #faf9f7 warm alabaster
BG_CARD = (255, 255, 255)
BG_SUBTLE = (243, 242, 238)     # #f3f2ee warm paper
BORDER = (226, 224, 217)        # #e2e0d9
INK = (20, 20, 19)              # #141413
INK_MUTED = (107, 106, 102)     # #6b6a66
INK_LIGHT = (145, 143, 136)
BLUE_DEEP = (30, 58, 138)       # #1e3a8a royal navy blue
BLUE_MID = (37, 99, 235)        # #2563eb cobalt
BLUE_SOFT = (239, 244, 255)     # #eff4ff soft blue tint
BG_DARK = (17, 19, 24)          # #111318 dark slate for final architecture contrast


def _font(size: int, bold: bool = False, serif: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
        ]
    elif serif:
        candidates = [
            "/System/Library/Fonts/NewYork.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Times.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                idx = 1 if (bold and path.endswith(".ttc")) else 0
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
    return ImageFont.load_default()


# Cached fonts
F_HERO = _font(86, serif=True)
F_H1 = _font(58, serif=True)
F_H2 = _font(36, bold=True)
F_BODY = _font(26)
F_SMALL = _font(20)
F_MONO = _font(19, mono=True)
F_MONO_LG = _font(24, mono=True)
F_MONO_SM = _font(16, mono=True)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_out(x: float) -> float:
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp(x)
    return 3 * x * x - 2 * x * x * x


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2, y), text, font=font, fill=fill)


def draw_water_dot_lattice(
    draw: ImageDraw.ImageDraw,
    t: float,
    ripple_center: tuple[float, float],
    ripple_radius: float,
    ripple_strength: float = 1.0,
    dark: bool = False,
    y_max: int = HEIGHT,
) -> None:
    """Render our signature interactive water-surface dot lattice with deep-blue concentric ripples."""
    spacing = 36
    rx, ry = ripple_center
    bg = BG_DARK if dark else BG_LIGHT
    base_col = (95, 108, 138) if dark else (188, 190, 196)
    active_col = (96, 165, 250) if dark else BLUE_DEEP

    for y in range(28, y_max, spacing):
        ny = y / max(1, y_max)
        mask_y = (1.0 - ny * 0.72)
        for x in range(36, WIDTH - 20, spacing):
            nx = x / WIDTH
            mask = math.sin(nx * math.pi) * mask_y
            if mask < 0.08:
                continue

            dx = x - rx
            dy = y - ry
            dist = math.hypot(dx, dy) + 1e-4
            ring_delta = abs(dist - ripple_radius)

            wave = math.sin(x * 0.008 + t * 2.2) * math.cos(y * 0.01 - t * 1.6) * 2.0
            energy = 0.0
            ox, oy = 0.0, wave

            if ring_delta < 140 and ripple_strength > 0.01:
                band = (1.0 - ring_delta / 140.0) ** 2 * ripple_strength
                ox += (dx / dist) * band * 16.0
                oy += (dy / dist) * band * 16.0
                energy = clamp(band * 1.15)

            px = x + ox
            py = y + oy
            r = 1.8 + energy * 2.6
            col = lerp_rgb(bg, lerp_rgb(base_col, active_col, energy), clamp((0.28 + energy * 0.72) * mask))
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col)


def draw_clipmind_logo(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    size: float,
    dark: bool = False,
    fade: float = 1.0,
) -> None:
    """Draw the polished Timeline Jump ClipMind brand mark."""
    bg = BG_DARK if dark else BG_LIGHT
    fg_main = lerp_rgb(bg, (242, 244, 248) if dark else INK, fade)
    fg_soft = lerp_rgb(bg, (95, 102, 118) if dark else (172, 170, 165), fade)
    accent = lerp_rgb(bg, (59, 130, 246) if dark else BLUE_DEEP, fade)

    u = size / 28.0
    x0 = cx - size / 2.0
    y0 = cy - size / 2.0
    rad = 1.5 * u

    # Top muted track
    draw.rounded_rectangle([x0 + 3*u, y0 + 6.25*u, x0 + 25*u, y0 + 9.25*u], radius=rad, fill=fg_soft)
    # Active middle track segments
    draw.rounded_rectangle([x0 + 3*u, y0 + 12.5*u, x0 + 9.5*u, y0 + 15.5*u], radius=rad, fill=fg_main)
    draw.rounded_rectangle([x0 + 16.5*u, y0 + 12.5*u, x0 + 25*u, y0 + 15.5*u], radius=rad, fill=fg_main)
    # Bottom muted track
    draw.rounded_rectangle([x0 + 3*u, y0 + 18.75*u, x0 + 19*u, y0 + 21.75*u], radius=rad, fill=fg_soft)
    # Deep-blue precision playhead jump marker
    draw.rounded_rectangle([x0 + 11.5*u, y0 + 4.5*u, x0 + 14.5*u, y0 + 23.5*u], radius=rad, fill=accent)


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: int = 24,
    fill: tuple[int, int, int] = BG_CARD,
    outline: tuple[int, int, int] = BORDER,
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    # Subtle diffused drop shadow
    draw.rounded_rectangle([x0 + 4, y0 + 10, x1 + 4, y1 + 14], radius=radius, fill=(232, 230, 224))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=width)


def _load_real_thumb(name_hint: str, size: tuple[int, int]) -> Image.Image | None:
    """Grab an actual indexed keyframe from data/keyframes if available for authentic UI realism."""
    kf_root = DATA_DIR / "keyframes"
    if not kf_root.exists():
        return None
    jpegs = sorted(kf_root.glob("*/*.jpg"))
    if not jpegs:
        return None
    idx = sum(ord(c) for c in name_hint) % len(jpegs)
    try:
        with Image.open(jpegs[idx]) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail(size)
            canvas = Image.new("RGB", size, (18, 20, 26))
            ox = (size[0] - rgb.width) // 2
            oy = (size[1] - rgb.height) // 2
            canvas.paste(rgb, (ox, oy))
            return canvas
    except Exception:
        return None


# ----------------------------------------------------------------------
# Scene Renderers (8 Choreographed Acts over 60 seconds)
# ----------------------------------------------------------------------
def render_frame(frame_idx: int, thumbs: dict[str, Image.Image | None]) -> Image.Image:
    t = frame_idx / FPS
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_LIGHT)
    draw = ImageDraw.Draw(img)

    # ==================================================================
    # SCENE 1 (0:00 – 0:07): Opening Water-Surface Ripple & Hook
    # ==================================================================
    if t < 7.0:
        lt = t
        draw_water_dot_lattice(
            draw, t, (WIDTH * 0.5, HEIGHT * 0.48), ripple_radius=lt * 190, ripple_strength=max(0.1, 1.0 - lt / 8.0)
        )
        # Subtle pill eyebrow
        p0 = ease_out(lt / 1.0)
        eyebrow = "CLIPMIND  ·  POWERED BY META MUSE EMBER"
        draw_centered_text(draw, WIDTH / 2, 340 + (1 - p0) * 18, eyebrow, F_MONO, lerp_rgb(BG_LIGHT, BLUE_DEEP, p0))

        # Two-beat headline reveal
        p1 = ease_out((lt - 0.5) / 1.1)
        p2 = ease_out((lt - 2.6) / 1.1)
        draw_centered_text(
            draw, WIDTH / 2, 415 + (1 - p1) * 24,
            "Every day, you capture hours of video.",
            F_HERO, lerp_rgb(BG_LIGHT, INK, p1),
        )
        if lt > 2.5:
            draw_centered_text(
                draw, WIDTH / 2, 525 + (1 - p2) * 24,
                "Until you need one second of it.",
                F_HERO, lerp_rgb(BG_LIGHT, BLUE_DEEP, p2),
            )
        return img

    # ==================================================================
    # SCENE 2 (0:07 – 0:17): Story 1 — Maya's 2h 14m Meeting -> 1:42:18 Jump
    # ==================================================================
    if t < 17.0:
        lt = t - 7.0
        draw_water_dot_lattice(draw, t, (WIDTH * 0.5, 200), ripple_radius=lt * 140, ripple_strength=0.45, y_max=420)

        # Scene label
        draw.text((120, 72), "01  ·  MEETING RECALL", font=F_MONO, fill=BLUE_DEEP)
        draw.text((120, 108), "Skip two hours of scrubbing.", font=F_H1, fill=INK)

        # Main ClipMind Window Card
        p_win = ease_out(lt / 0.8)
        dy = (1 - p_win) * 30
        draw_rounded_card(draw, (120, 210 + dy, 1800, 960 + dy), radius=26)

        # Top toast: 2h 14m recording
        draw.rounded_rectangle([165, 250 + dy, 690, 300 + dy], radius=12, fill=BG_SUBTLE, outline=BORDER)
        draw.ellipse([186, 267 + dy, 200, 281 + dy], fill=BLUE_MID)
        draw.text((215, 262 + dy), "Cloud Recording  ·  Product_Sync.mp4  (2h 14m 08s)", font=F_MONO_SM, fill=INK_MUTED)

        # Animated typing in ClipMind Composer
        q_full = "What design change did the PM ask for on the checkout screen?"
        typed_n = int(clamp((lt - 0.8) / 2.6) * len(q_full))
        q_shown = q_full[:typed_n] + ("|" if (lt < 3.6 and int(lt * 3) % 2 == 0) else "")
        draw.rounded_rectangle([165, 330 + dy, 1755, 425 + dy], radius=18, fill=BG_LIGHT, outline=BLUE_DEEP if lt > 0.8 else BORDER, width=2)
        draw.text((200, 362 + dy), q_shown or "Ask anything about your recordings...", font=F_BODY, fill=INK if q_shown else INK_LIGHT)
        # Submit button
        draw.rounded_rectangle([1675, 348 + dy, 1735, 408 + dy], radius=14, fill=BLUE_DEEP)
        draw.text((1695, 362 + dy), "→", font=F_H2, fill=(255, 255, 255))

        # Result appears after t=3.8s
        if lt >= 3.8:
            pr = ease_out((lt - 3.8) / 0.7)
            ry = (1 - pr) * 24
            # Left: Video Jump Frame + Highlighted 2h14m timeline
            draw.rounded_rectangle([165, 465 + dy + ry, 1080, 915 + dy + ry], radius=20, fill=(18, 20, 26))
            th = thumbs.get("meeting")
            if th:
                img.paste(th, (180, int(480 + dy + ry)))
            # Timestamp jump pill
            draw.rounded_rectangle([195, 495 + dy + ry, 510, 540 + dy + ry], radius=12, fill=BLUE_DEEP)
            draw.text((215, 506 + dy + ry), "JUMPED TO  1:42:18 – 1:43:04", font=F_MONO_SM, fill=(255, 255, 255))

            # Timeline scrubber with highlighted blue segment at 76%
            bar_y = 855 + dy + ry
            draw.rounded_rectangle([195, bar_y, 1050, bar_y + 14], radius=7, fill=(55, 60, 72))
            draw.rounded_rectangle([830, bar_y, 885, bar_y + 14], radius=7, fill=(96, 165, 250))
            play_x = lerp(832, 882, clamp((lt - 4.2) / 5.0))
            draw.ellipse([play_x - 10, bar_y - 4, play_x + 10, bar_y + 18], fill=(255, 255, 255))
            draw.text((195, bar_y + 24), "1:42:18 / 2:14:08   ·   3-Way RRF: 44ms", font=F_MONO_SM, fill=(180, 188, 205))

            # Right: Grounded Answer Card
            draw.rounded_rectangle([1115, 465 + dy + ry, 1755, 915 + dy + ry], radius=20, fill=BG_LIGHT, outline=BORDER, width=2)
            draw.text((1150, 498 + dy + ry), "GROUNDED ANSWER  ·  MUSE EMBER", font=F_MONO_SM, fill=BLUE_DEEP)
            lines = [
                "At 1:42:18, David asked to increase",
                "checkout button padding to 16px and",
                "move the promo code field below the",
                "order total before Friday's release.",
            ]
            for i, ln in enumerate(lines):
                draw.text((1150, 545 + i * 40 + dy + ry), ln, font=F_BODY, fill=INK)

            draw.rounded_rectangle([1150, 745 + dy + ry, 1720, 880 + dy + ry], radius=14, fill=BLUE_SOFT)
            draw.text((1175, 765 + dy + ry), "AGENT TRACE (3 STEPS)", font=F_MONO_SM, fill=BLUE_DEEP)
            draw.text((1175, 798 + dy + ry), "1. search_clips (44ms)  ->  top hit 1:42:18", font=F_MONO_SM, fill=INK_MUTED)
            draw.text((1175, 826 + dy + ry), "2. inspect_moment  ->  verified Figma OCR", font=F_MONO_SM, fill=INK_MUTED)
            draw.text((1175, 852 + dy + ry), "3. update_memory  ->  cached in VTree", font=F_MONO_SM, fill=INK_MUTED)
        return img

    # ==================================================================
    # SCENE 3 (0:17 – 0:27): Story 2 — Central Park Runner + Meta AI Glasses + GPS Map Pin
    # ==================================================================
    if t < 27.0:
        lt = t - 17.0
        draw.text((120, 72), "02  ·  META AI GLASSES + SPATIAL GPS RECALL", font=F_MONO, fill=BLUE_DEEP)
        draw.text((120, 108), "Find what flashed past for two seconds.", font=F_H1, fill=INK)

        p = ease_out(lt / 0.8)
        dy = (1 - p) * 28
        draw_rounded_card(draw, (120, 210 + dy, 1800, 960 + dy), radius=26)

        # Query bar
        q_full = "Where did we see that food cart in Central Park yesterday? Exact location."
        typed_n = int(clamp((lt - 0.5) / 2.2) * len(q_full))
        draw.rounded_rectangle([165, 250 + dy, 1755, 335 + dy], radius=16, fill=BG_LIGHT, outline=BLUE_DEEP, width=2)
        draw.text((200, 278 + dy), q_full[:typed_n], font=F_BODY, fill=INK)

        if lt >= 2.8:
            pr = ease_out((lt - 2.8) / 0.7)
            ry = (1 - pr) * 22
            # Left: Stylized Clean Vector Map of Central Park with pulsing deep-blue GPS Pin
            mx0, my0, mx1, my1 = 165, 375 + dy + ry, 1060, 915 + dy + ry
            draw.rounded_rectangle([mx0, my0, mx1, my1], radius=20, fill=(235, 240, 234), outline=BORDER, width=2)
            # Stylized park paths & lawn blocks
            draw.rounded_rectangle([mx0 + 50, my0 + 45, mx0 + 420, my0 + 260], radius=18, fill=(214, 228, 212))
            draw.rounded_rectangle([mx0 + 480, my0 + 60, mx1 - 50, my0 + 300], radius=18, fill=(214, 228, 212))
            draw.rounded_rectangle([mx0 + 80, my0 + 320, mx1 - 80, my1 - 50], radius=18, fill=(214, 228, 212))
            draw.line([(mx0 + 20, my0 + 290), (mx1 - 20, my0 + 290)], fill=(255, 255, 255), width=14)
            draw.line([(mx0 + 450, my0 + 20), (mx0 + 450, my1 - 20)], fill=(255, 255, 255), width=14)

            # Pulsing concentric blue GPS radar rings
            pin_x, pin_y = mx0 + 650, my0 + 235
            pulse = (lt * 1.4) % 1.0
            rad = 18 + pulse * 68
            ring_col = lerp_rgb(BLUE_MID, (214, 228, 212), pulse)
            draw.ellipse([pin_x - rad, pin_y - rad, pin_x + rad, pin_y + rad], outline=ring_col, width=4)
            draw.ellipse([pin_x - 16, pin_y - 16, pin_x + 16, pin_y + 16], fill=BLUE_DEEP, outline=(255, 255, 255), width=5)

            # Floating map callout
            draw.rounded_rectangle([pin_x - 180, pin_y - 98, pin_x + 190, pin_y - 28], radius=14, fill=(255, 255, 255), outline=BLUE_DEEP, width=2)
            draw.text((pin_x - 160, pin_y - 84), "Conservatory East Path", font=F_SMALL, fill=INK)
            draw.text((pin_x - 160, pin_y - 56), "40.77260, -73.97120  ·  Yesterday 08:19", font=F_MONO_SM, fill=BLUE_DEEP)

            # Right: Fleeting Keyframe + Classical Visual Radar Card
            draw.rounded_rectangle([1100, 375 + dy + ry, 1755, 915 + dy + ry], radius=20, fill=BG_LIGHT, outline=BORDER, width=2)
            draw.text((1135, 405 + dy + ry), "ALGORITHMIC RRF + HSV RADAR  ·  48ms MATCH", font=F_MONO_SM, fill=BLUE_DEEP)
            th = thumbs.get("park")
            if th:
                img.paste(th, (1135, int(445 + dy + ry)))
            draw.text((1135, 765 + dy + ry), "“It was on the east side of the meadow,”", font=F_BODY, fill=INK)
            draw.text((1135, 805 + dy + ry), "captured for 2.4s in yesterday’s run.", font=F_BODY, fill=INK_MUTED)
            draw.rounded_rectangle([1135, 852 + dy + ry, 1490, 892 + dy + ry], radius=10, fill=BLUE_SOFT)
            draw.text((1155, 862 + dy + ry), "Peak Frame @ 04:12  ·  94% Match", font=F_MONO_SM, fill=BLUE_DEEP)
        return img

    # ==================================================================
    # SCENE 4 (0:27 – 0:36): Story 3 — Lakeside Fisherman & Forgotten Instagram Reel
    # ==================================================================
    if t < 36.0:
        lt = t - 27.0
        draw.text((120, 72), "03  ·  SOCIAL SCROLL RECOVERY", font=F_MONO, fill=BLUE_DEEP)
        draw.text((120, 108), "Recover that reel you forgot to save.", font=F_H1, fill=INK)

        p = ease_out(lt / 0.8)
        dy = (1 - p) * 28
        draw_rounded_card(draw, (120, 210 + dy, 1800, 960 + dy), radius=26)

        q_full = "Instagram reel from last night showing how to rig bait on a hook"
        typed_n = int(clamp((lt - 0.5) / 2.0) * len(q_full))
        draw.rounded_rectangle([165, 250 + dy, 1755, 335 + dy], radius=16, fill=BG_LIGHT, outline=BLUE_DEEP, width=2)
        draw.text((200, 278 + dy), q_full[:typed_n], font=F_BODY, fill=INK)

        if lt >= 2.6:
            pr = ease_out((lt - 2.6) / 0.7)
            ry = (1 - pr) * 20
            # Left: Captured Reel Frame
            draw.rounded_rectangle([165, 375 + dy + ry, 920, 915 + dy + ry], radius=20, fill=(18, 20, 26))
            th = thumbs.get("reel")
            if th:
                img.paste(th, (185, int(415 + dy + ry)))
            draw.rounded_rectangle([195, 395 + dy + ry, 540, 438 + dy + ry], radius=10, fill=BLUE_DEEP)
            draw.text((212, 406 + dy + ry), "INSTAGRAM SCROLL  ·  LAST NIGHT 21:44", font=F_MONO_SM, fill=(255, 255, 255))
            draw.text((195, 862 + dy + ry), "instagram.com/reel/Cx8kL2m9  ·  0:14 – 0:29", font=F_MONO_SM, fill=(175, 195, 235))

            # Right: Interactive Step-by-Step Action Card
            draw.rounded_rectangle([960, 375 + dy + ry, 1755, 915 + dy + ry], radius=20, fill=BG_LIGHT, outline=BORDER, width=2)
            draw.text((1000, 408 + dy + ry), "ACTION CARD  ·  STEP-BY-STEP RIG", font=F_MONO_SM, fill=BLUE_DEEP)
            draw.text((1000, 448 + dy + ry), "Texas-Rig Soft Bait (No-Slip)", font=F_H2, fill=INK)
            steps = [
                "01   Insert hook point 1/4 inch into nose of bait",
                "02   Bring point out the side and slide up to the eye",
                "03   Rotate hook 180° and skin-hook point flush",
                "04   Pull taut so bait sits straight without spinning",
            ]
            for i, st in enumerate(steps):
                sp = ease_out((lt - 3.0 - i * 0.35) / 0.5)
                if sp <= 0:
                    continue
                sy = 525 + i * 82 + (1 - sp) * 14 + dy + ry
                draw.rounded_rectangle([1000, sy, 1715, sy + 64], radius=14, fill=(255, 255, 255), outline=BORDER)
                draw.text((1026, sy + 18), st, font=F_SMALL, fill=INK)
        return img

    # ==================================================================
    # SCENE 5 (0:36 – 0:45): How It Works — Quiet Background Sync
    # ==================================================================
    if t < 45.0:
        lt = t - 36.0
        draw_water_dot_lattice(draw, t, (WIDTH * 0.5, HEIGHT * 0.55), ripple_radius=lt * 150, ripple_strength=0.55)
        draw_centered_text(draw, WIDTH / 2, 86, "EFFORTLESS BACKGROUND SYNC", F_MONO, BLUE_DEEP)
        draw_centered_text(draw, WIDTH / 2, 126, "Just like an extension. Across every device.", F_H1, INK)

        # 3 Source Devices on Left -> Animated Blue Data Pulses -> Local ClipMind Hub on Right
        sources = [
            ("Laptop Extension", "Screen scrolls & meetings", 310),
            ("Phone Companion", "Reels, voice notes & clips", 530),
            ("Meta AI Glasses", "First-person POV + GPS", 750),
        ]
        hub_x, hub_y = 1430, 565

        for idx, (title, sub, cy) in enumerate(sources):
            p = ease_out((lt - idx * 0.25) / 0.7)
            sx0, sy0, sx1, sy1 = 170, cy - 68, 690, cy + 68
            draw_rounded_card(draw, (sx0, sy0 + (1 - p) * 20, sx1, sy1 + (1 - p) * 20), radius=22)
            draw.ellipse([sx0 + 30, cy - 22 + (1 - p) * 20, sx0 + 74, cy + 22 + (1 - p) * 20], fill=BLUE_SOFT)
            draw.ellipse([sx0 + 44, cy - 8 + (1 - p) * 20, sx0 + 60, cy + 8 + (1 - p) * 20], fill=BLUE_DEEP)
            draw.text((sx0 + 96, cy - 32 + (1 - p) * 20), title, font=F_H2, fill=INK)
            draw.text((sx0 + 96, cy + 14 + (1 - p) * 20), sub, font=F_SMALL, fill=INK_MUTED)

            # Connecting line + animated traveling pulse dot
            draw.line([(sx1 + 10, cy), (hub_x - 210, hub_y)], fill=BORDER, width=3)
            prog = (lt * 0.65 + idx * 0.33) % 1.0
            px = lerp(sx1 + 10, hub_x - 210, prog)
            py = lerp(cy, hub_y, prog)
            draw.ellipse([px - 9, py - 9, px + 9, py + 9], fill=BLUE_MID)

        # Central Local ClipMind Hub Card
        draw_rounded_card(draw, (hub_x - 200, hub_y - 165, hub_x + 310, hub_y + 165), radius=30, outline=BLUE_DEEP, width=3)
        draw_clipmind_logo(draw, hub_x + 55, hub_y - 82, 74, dark=False, fade=1.0)
        draw_centered_text(draw, hub_x + 55, hub_y - 25, "ClipMind", F_H1, INK)
        draw_centered_text(draw, hub_x + 55, hub_y + 52, "Local-First Memory Engine", F_SMALL, INK_MUTED)
        draw_centered_text(draw, hub_x + 55, hub_y + 92, "Private SQLite  ·  Zero Cloud Lock-In", F_MONO_SM, BLUE_DEEP)
        return img

    # ==================================================================
    # SCENE 6 (0:45 – 0:53): 3-Stage Architecture + $0.22/hr Unit Economics
    # ==================================================================
    if t < 53.0:
        lt = t - 45.0
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
        draw = ImageDraw.Draw(img)
        draw_water_dot_lattice(draw, t, (WIDTH * 0.5, 220), ripple_radius=lt * 160, ripple_strength=0.6, dark=True, y_max=520)

        draw_centered_text(draw, WIDTH / 2, 82, "UNDER THE HOOD  ·  BEYOND BASIC RAG", F_MONO, (147, 197, 253))
        draw_centered_text(draw, WIDTH / 2, 126, "Native multimodal reasoning at $0.22 / hr.", F_H1, (245, 246, 250))

        cards = [
            ("01", "Pure-Algorithmic RRF", "FTS5 BM25 + Char TF-IDF\n+ Fuzzy Entity Graph + HSV\nwith ZERO external models.", "LOCAL  ·  $0.00"),
            ("02", "Meta Muse Ember 1.0", "Native input_video + audio\ningestion via Responses API.\n540p @ 2 FPS indexing.", "NATIVE VIDEO + AUDIO"),
            ("03", "4-Tool Agentic Recall", "3-Way RRF + Entity Graph +\ncoarse-to-fine re-watch with\nVTree write-back cache.", "HARD CAP  ·  $8.50"),
        ]
        for i, (num, title, desc, badge) in enumerate(cards):
            p = ease_out((lt - i * 0.35) / 0.7)
            cx0 = 120 + i * 575
            cy0 = 265 + (1 - p) * 32
            cx1, cy1 = cx0 + 530, cy0 + 470
            draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=26, fill=(26, 30, 40), outline=(59, 130, 246) if i == 1 else (52, 58, 74), width=2)
            draw.text((cx0 + 38, cy0 + 36), num, font=F_MONO_LG, fill=(96, 165, 250))
            draw.text((cx0 + 38, cy0 + 90), title, font=F_H2, fill=(255, 255, 255))
            for li, line in enumerate(desc.splitlines()):
                draw.text((cx0 + 38, cy0 + 165 + li * 42), line, font=F_BODY, fill=(180, 188, 204))
            draw.rounded_rectangle([cx0 + 38, cy1 - 78, cx1 - 38, cy1 - 30], radius=12, fill=(30, 58, 138))
            draw.text((cx0 + 58, cy1 - 65), badge, font=F_MONO_SM, fill=(219, 234, 254))

        # Bottom unit-economics bar
        draw.rounded_rectangle([120, 795, 1800, 935], radius=22, fill=(22, 26, 35), outline=(45, 52, 68), width=2)
        draw.text((160, 825), "LIVE BUDGET CIRCUIT BREAKER", font=F_MONO_SM, fill=(147, 197, 253))
        draw.text((160, 862), "3-Way RRF MRR: 0.9531   ·   Live Lens Radar: <80ms   ·   On-the-Fly FFmpeg Supercuts", font=F_BODY, fill=(235, 240, 248))
        draw.text((1460, 848), "$0.22 / hr  (< $8.50 cap)", font=F_MONO_LG, fill=(96, 165, 250))
        return img

    # ==================================================================
    # SCENE 7 (0:53 – 1:00): Signature End Card over Water-Surface Ripple
    # ==================================================================
    lt = t - 53.0
    draw_water_dot_lattice(
        draw,
        t,
        (WIDTH * 0.5, HEIGHT * 0.5),
        ripple_radius=lt * 175,
        ripple_strength=max(0.15, 1.0 - lt / 7.5),
        dark=False,
    )
    p = ease_out(lt / 1.2)
    p_sub = ease_out((lt - 0.9) / 1.1)

    # Centered polished Timeline Jump mark + editorial ClipMind wordmark
    draw_clipmind_logo(draw, WIDTH / 2, 355 + (1 - p) * 14, 96, dark=False, fade=p)
    draw_centered_text(draw, WIDTH / 2, 425 + (1 - p) * 18, "ClipMind", _font(118, serif=True), lerp_rgb(BG_LIGHT, INK, p))
    draw_centered_text(
        draw,
        WIDTH / 2,
        585 + (1 - p_sub) * 14,
        "Remember everything you’ve seen.",
        F_H2,
        lerp_rgb(BG_LIGHT, INK_MUTED, p_sub),
    )
    draw_centered_text(
        draw,
        WIDTH / 2,
        650 + (1 - p_sub) * 12,
        "BUILT WITH META MUSE EMBER 1.0   ·   LOCAL-FIRST MULTIMODAL MEMORY",
        F_MONO,
        lerp_rgb(BG_LIGHT, BLUE_DEEP, p_sub),
    )
    return img


# ----------------------------------------------------------------------
# Procedural Studio Background Score v3 (Warm, Lush, Zero Harsh Drums, True 1s Silence -> Melodic Drop at 0:36)
# ----------------------------------------------------------------------
def synthesize_score(out_wav: Path, duration_sec: float = DURATION_SEC, sr: int = 44100) -> Path:
    from scipy.signal import butter, sosfilt

    n_samples = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    # Lush Dmaj9 -> Bm9 -> Gmaj9 -> A6/9 progression
    chords = [
        [146.83, 220.00, 277.18, 329.63, 369.99],  # Dmaj9
        [123.47, 185.00, 246.94, 277.18, 369.99],  # Bm9
        [98.00, 196.00, 246.94, 293.66, 369.99],   # Gmaj7
        [110.00, 220.00, 277.18, 329.63, 440.00],  # Aadd9
    ]
    bass_roots = [73.42, 61.74, 49.00, 55.00]  # D2, B1, G1, A1

    # Exact musical grid aligned so bar 16 starts cleanly at 36.0s (after 1.0s total silence 35.0-36.0s)
    bar_sec = 2.25  # ~106.7 BPM
    beat_sec = bar_sec / 4.0
    num_bars = int(duration_sec / bar_sec) + 1

    for bar in range(num_bars):
        start_s = bar * bar_sec
        if start_s >= duration_sec - 1.5:
            break
        # Leave 35.0s -> 36.0s completely silent for a true dramatic breath before the drop
        if 34.8 <= start_s < 35.9:
            continue

        chord = chords[bar % len(chords)]
        root = bass_roots[bar % len(bass_roots)]
        i0 = int(start_s * sr)
        dur = min(bar_sec * 1.15, duration_sec - start_s)
        n = int(dur * sr)
        if n <= 0:
            continue
        lt = np.linspace(0.0, dur, n, endpoint=False)

        in_drop = 36.0 <= start_s < 53.5
        in_intro = start_s < 34.8

        env_piano = (1.0 - np.exp(-lt * 26.0)) * np.exp(-lt * 1.05)
        env_pad = np.sin(np.pi * np.clip(lt / dur, 0, 1)) ** 1.35

        seg_l = np.zeros(n)
        seg_r = np.zeros(n)

        # Warm felt piano + wide velvet pad
        for idx, freq in enumerate(chord):
            # Pure warm fundamental + soft 2nd harmonic only (no metallic upper harmonics)
            w_l = np.sin(2 * np.pi * freq * lt) + 0.14 * np.sin(2 * np.pi * freq * 2 * lt) * np.exp(-lt * 3.0)
            w_r = np.sin(2 * np.pi * (freq * 1.0016) * lt) + 0.14 * np.sin(2 * np.pi * freq * 2 * lt) * np.exp(-lt * 3.0)
            p_amp = (0.085 if idx == 0 else 0.052) * (1.15 if in_drop else 0.92)
            pad_amp = 0.048 if in_drop else 0.024
            seg_l += w_l * env_piano * p_amp + np.sin(2 * np.pi * freq * lt) * env_pad * pad_amp
            seg_r += w_r * env_piano * p_amp + np.sin(2 * np.pi * freq * 1.0022 * lt) * env_pad * pad_amp

        # Gentle melodic arpeggio during stories (0:09 – 0:34.5)
        if in_intro and start_s >= 8.5:
            for b in range(4):
                bi0 = int(b * beat_sec * sr)
                bn = min(int(0.55 * sr), n - bi0)
                if bn > 0:
                    blt = np.linspace(0.0, bn / sr, bn, endpoint=False)
                    f_note = chord[(b + 1) % len(chord)] * 2.0
                    # Soft kalimba/marimba sine pluck
                    note = np.sin(2 * np.pi * f_note * blt) * (1.0 - np.exp(-blt * 55.0)) * np.exp(-blt * 6.5) * 0.042
                    pan = 0.38 if b % 2 == 0 else 0.62
                    seg_l[bi0 : bi0 + bn] += note * (1.0 - pan)
                    seg_r[bi0 : bi0 + bn] += note * pan

        # MELODIC, WARM, PLEASING BEAT DROP (0:36.0 – 0:53.5) — zero harsh drums!
        if in_drop:
            # 1. Velvety sidechain-pumped deep sub-bass (smooth breathing groove)
            beat_phase = (lt % beat_sec) / beat_sec
            sidechain = 0.35 + 0.65 * (1.0 - np.exp(-beat_phase * 5.5))
            sub = (
                np.sin(2 * np.pi * root * lt) * 0.16
                + np.sin(2 * np.pi * (root * 2.0) * lt) * 0.045
            ) * sidechain * env_pad
            seg_l += sub
            seg_r += sub

            # 2. Ultra-soft, deep, rounded sub-thump on beats 1 & 3 (warm <85Hz pulse, never clicky/harsh)
            for b in (0, 2):
                bi0 = int(b * beat_sec * sr)
                bn = min(int(0.22 * sr), n - bi0)
                if bn > 0:
                    blt = np.linspace(0.0, bn / sr, bn, endpoint=False)
                    thump_f = 46.0 + 36.0 * np.exp(-blt * 22.0)
                    thump = np.sin(2 * np.pi * thump_f * blt) * (1.0 - np.exp(-blt * 70.0)) * np.exp(-blt * 11.0) * 0.16
                    seg_l[bi0 : bi0 + bn] += thump
                    seg_r[bi0 : bi0 + bn] += thump

            # 3. Warm lush octave shimmer & melodic kalimba ostinato (gives uplifting drop feel)
            pattern = [1, 2, 3, 4, 3, 2, 4, 2]
            for step, note_idx in enumerate(pattern):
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

            # 4. Warm octave upper pad bloom for cinematic lift
            high_pad = np.sin(2 * np.pi * (chord[2] * 2.0) * lt) * env_pad * sidechain * 0.025
            seg_l += high_pad * 0.9
            seg_r += high_pad * 1.1

        left[i0 : i0 + n] += seg_l
        right[i0 : i0 + n] += seg_r

    # Enforce TRUE 1.0-second COMPLETE SILENCE from 35.0s to 36.0s (smooth 80ms fade-out into 35.0s, crisp 25ms bloom at 36.0s)
    silence_mask = np.ones(n_samples, dtype=np.float64)
    s_fade_out_0 = int(34.85 * sr)
    s_silent_0 = int(35.00 * sr)
    s_silent_1 = int(36.00 * sr)
    s_fade_in_1 = int(36.03 * sr)
    silence_mask[s_fade_out_0:s_silent_0] = np.linspace(1.0, 0.0, s_silent_0 - s_fade_out_0)
    silence_mask[s_silent_0:s_silent_1] = 0.0
    silence_mask[s_silent_1:s_fade_in_1] = np.linspace(0.0, 1.0, s_fade_in_1 - s_silent_1)

    left *= silence_mask
    right *= silence_mask

    # Silky analog low-pass filter (3.2 kHz) so the entire track is warm and velvety to the ears
    sos = butter(4, 3200.0, btype="low", fs=sr, output="sos")
    left = sosfilt(sos, left)
    right = sosfilt(sos, right)

    # Gentle master fade-in, fade-out & balanced comfortable loudness
    fade_in = np.clip(t / 1.8, 0.0, 1.0)
    fade_out = np.clip((duration_sec - t) / 4.0, 0.0, 1.0)
    env = fade_in * fade_out
    left = np.tanh(left * env * 1.15) * 0.72
    right = np.tanh(right * env * 1.15) * 0.72

    stereo = np.empty((n_samples, 2), dtype=np.int16)
    stereo[:, 0] = (left * 32767).astype(np.int16)
    stereo[:, 1] = (right * 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return out_wav


def render_launch_video(out_path: Path | None = None) -> Path:
    out_mp4 = out_path or (DATA_DIR / "demo" / "clipmind_launch_draft_v3.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()

    thumbs = {
        "meeting": _load_real_thumb("meeting_office", (885, 355)),
        "park": _load_real_thumb("central_park", (585, 300)),
        "reel": _load_real_thumb("bait_reel", (715, 425)),
    }

    with tempfile.TemporaryDirectory(prefix="clipmind_demo_") as tmpdir:
        wav_path = synthesize_score(Path(tmpdir) / "score.wav")

        # Stream raw RGB24 frames directly into ffmpeg stdin (zero temp PNG disk overhead!)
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
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for f_idx in range(TOTAL_FRAMES):
                frame = render_frame(f_idx, thumbs)
                proc.stdin.write(frame.tobytes())
                if f_idx % 300 == 0:
                    print(f"Rendered {f_idx}/{TOTAL_FRAMES} frames ({f_idx/FPS:.0f}s / {DURATION_SEC:.0f}s)...", flush=True)
            proc.stdin.close()
        finally:
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg exited with code {ret}")

    print(f"DONE: {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MB)")
    return out_mp4


if __name__ == "__main__":
    render_launch_video()
