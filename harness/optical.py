"""Text as images, for a model that reads images for fewer input tokens than the text costs.

Needs Pillow (the ``optical`` extra). What was measured, and on which models, is in
``scripts/optical_kill_test.py``: the endpoint bills one token per 32x32 pixels, and Verdana
at 12px is the smallest rendering Qwen reads back as well as text, at about half the tokens.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PATCH = 32  # pixels a side of what the endpoint bills as one token, so sizes are whole patches
PAGE_WIDTH = 1024
MAX_IMAGE_HEIGHT = 1024
MARGIN = 6
FONT = Path("/System/Library/Fonts/Supplemental/Verdana.ttf")  # macOS; pass another elsewhere
FONT_PX = 12


def _wrap(line: str, font: Any, width: int) -> list[str]:
    rows: list[str] = []
    current = ""
    for word in line.replace("\t", " ").split(" "):  # a tab has no glyph
        candidate = f"{current} {word}" if current else word
        if current and font.getlength(candidate) > width:
            rows.append(current)
            current = word
        else:
            current = candidate
        while font.getlength(current) > width:  # one word wider than the page
            cut = max(1, int(len(current) * width / font.getlength(current)) - 1)
            rows.append(current[:cut])
            current = current[cut:]
    rows.append(current)
    return rows


def render(lines: Sequence[str], font: Path = FONT, px: int = FONT_PX) -> list[Any]:
    """``lines`` as black text on white images, top to bottom, each line starting a new row.
    Images are :data:`PAGE_WIDTH` wide and at most :data:`MAX_IMAGE_HEIGHT` high."""
    from PIL import Image, ImageDraw, ImageFont

    if not font.is_file():
        raise FileNotFoundError(f"font {font} not found: pass the path of a TrueType font")
    face = ImageFont.truetype(str(font), px)
    ascent, descent = face.getmetrics()
    row_height = ascent + descent + max(1, px // 8)
    rows = [row for line in lines for row in _wrap(line, face, PAGE_WIDTH - 2 * MARGIN)]
    per_image = (MAX_IMAGE_HEIGHT - 2 * MARGIN) // row_height
    images = []
    for start in range(0, len(rows), per_image):
        chunk = rows[start : start + per_image]
        needed = len(chunk) * row_height + 2 * MARGIN
        height = -(-needed // PATCH) * PATCH
        image = Image.new("RGB", (PAGE_WIDTH, height), "white")
        draw = ImageDraw.Draw(image)
        for r, row in enumerate(chunk):
            draw.text((MARGIN, MARGIN + r * row_height), row, fill="black", font=face)
        images.append(image)
    return images


def png(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def render_png(lines: Sequence[str], font: Path = FONT, px: int = FONT_PX) -> list[bytes]:
    return [png(image) for image in render(lines, font, px)]


def image_tokens(images: Sequence[Any]) -> int:
    """What the images cost at one token per patch (the endpoint adds a couple per image)."""
    return sum(image.width * image.height for image in images) // PATCH**2
