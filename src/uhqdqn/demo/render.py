"""Frame encoding helpers (Pillow)."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw


def to_jpeg_b64(frame: np.ndarray, max_w: int = 520, quality: int = 82) -> str:
    img = Image.fromarray(frame)
    if img.width > max_w:
        img = img.resize((max_w, max(1, int(img.height * max_w / img.width))), Image.BILINEAR)
    elif img.width < 360:  # small renders (maze) are enlarged with nearest-neighbour to keep crisp cells
        k = max(1, 360 // img.width)
        img = img.resize((img.width * k, img.height * k), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def overlay_text(frame: np.ndarray, lines: list) -> np.ndarray:
    """Burn a small caption (real run information) into a frame, e.g. for recorded videos."""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    h = 14 * len(lines) + 6
    d.rectangle([0, 0, img.width, h], fill=(0, 0, 0, 150))
    for i, line in enumerate(lines):
        d.text((6, 3 + 14 * i), line, fill=(255, 255, 255, 255))
    return np.asarray(img)
