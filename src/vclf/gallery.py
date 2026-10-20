"""Side-by-side review gallery: two frames of a video, its ground-truth class, and what
each classifier predicted (green = matches the ground truth, red = does not).

One row per video; rows are grouped by ground-truth class so the mistakes of a class
sit together. Pages are plain JPEGs so they can be viewed directly on GitHub.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

FRAME_W, FRAME_H = 256, 144
BOX_W = 205
PAD = 8
ROW_H = FRAME_H + 2 * PAD
WIDTH = PAD + 2 * (FRAME_W + PAD) + 3 * (BOX_W + PAD)
HEADER_H = 64

GREEN, RED, GREY, INK, PAPER = (46, 160, 67), (207, 34, 46), (87, 96, 106), (255, 255, 255), (246, 248, 250)


@dataclass
class Row:
    video_id: str
    split: str
    truth: str
    zero_shot: str
    probe: str
    frames: list[Image.Image]  # exactly two


def _font(size: int):
    return ImageFont.load_default(size=size)


def _fit(img: Image.Image) -> Image.Image:
    """Letterbox into FRAME_W x FRAME_H (keeps aspect ratio)."""
    im = img.copy()
    im.thumbnail((FRAME_W, FRAME_H))
    tile = Image.new("RGB", (FRAME_W, FRAME_H), (0, 0, 0))
    tile.paste(im, ((FRAME_W - im.width) // 2, (FRAME_H - im.height) // 2))
    return tile


def _box(draw: ImageDraw.ImageDraw, x: int, y: int, title: str, text: str, colour) -> None:
    draw.rounded_rectangle([x, y, x + BOX_W, y + FRAME_H], radius=8, fill=colour)
    draw.text((x + 10, y + 8), title, fill=INK, font=_font(15))
    # wrap the class name on underscores so long names stay inside the box
    words = text.replace("_", " ").split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 14 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    for i, ln in enumerate(lines):
        draw.text((x + 10, y + 42 + i * 28), ln, fill=INK, font=_font(24))


def render_row(row: Row) -> Image.Image:
    img = Image.new("RGB", (WIDTH, ROW_H), PAPER)
    d = ImageDraw.Draw(img)
    x, y = PAD, PAD
    for f in row.frames:
        img.paste(_fit(f), (x, y))
        x += FRAME_W + PAD
    d.text((PAD + 4, y + 4), f"{row.video_id} [{row.split}]", fill=INK, font=_font(14),
           stroke_width=2, stroke_fill=(0, 0, 0))
    _box(d, x, y, "GROUND TRUTH", row.truth, GREY)
    x += BOX_W + PAD
    _box(d, x, y, "ZERO-SHOT", row.zero_shot, GREEN if row.zero_shot == row.truth else RED)
    x += BOX_W + PAD
    _box(d, x, y, "PROBE (cross-val)", row.probe, GREEN if row.probe == row.truth else RED)
    return img


def render_pages(rows: list[Row], per_page: int = 15, title: str = "") -> list[Image.Image]:
    pages = []
    n_pages = max(1, -(-len(rows) // per_page))
    for p in range(n_pages):
        chunk = rows[p * per_page:(p + 1) * per_page]
        page = Image.new("RGB", (WIDTH, HEADER_H + ROW_H * len(chunk)), PAPER)
        d = ImageDraw.Draw(page)
        zs = sum(r.zero_shot == r.truth for r in chunk)
        pr = sum(r.probe == r.truth for r in chunk)
        d.text((PAD + 4, 8), f"{title}  -  page {p + 1}/{n_pages}", fill=(0, 0, 0), font=_font(24))
        d.text((PAD + 4, 38), f"this page: zero-shot correct {zs}/{len(chunk)}, probe correct {pr}/{len(chunk)}"
                              "   (green = matches ground truth, red = wrong)", fill=GREY, font=_font(16))
        for i, r in enumerate(chunk):
            page.paste(render_row(r), (0, HEADER_H + i * ROW_H))
        pages.append(page)
    return pages
