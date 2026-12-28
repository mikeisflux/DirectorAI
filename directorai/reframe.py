"""Local image helpers for getting panels into the movie's aspect ratio."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def fit_inside(path: Path, dest: Path, width: int, height: int) -> tuple[int, int, int, int]:
    """Resize the panel to fit inside width x height; return (left, top, right, bottom) padding needed."""
    img = _read(path)
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = min(width, max(2, round(w * scale))), min(height, max(2, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
    cv2.imwrite(str(dest), cv2.resize(img, (nw, nh), interpolation=interp))
    left, top = (width - nw) // 2, (height - nh) // 2
    return left, top, width - nw - left, height - nh - top


def blur_fill(path: Path, dest: Path, width: int, height: int) -> None:
    """Panel centred over a blurred, darkened, zoomed copy of itself."""
    img = _read(path)
    h, w = img.shape[:2]
    cover = max(width / w, height / h)
    bg = cv2.resize(img, (max(width, round(w * cover)), max(height, round(h * cover))), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (bg.shape[0] - height) // 2, (bg.shape[1] - width) // 2
    bg = bg[y0 : y0 + height, x0 : x0 + width]
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=width / 40)
    bg = (bg * 0.55).astype(np.uint8)

    scale = min(width / w, height / h)
    nw, nh = min(width, round(w * scale)), min(height, round(h * scale))
    fg = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    x, y = (width - nw) // 2, (height - nh) // 2
    bg[y : y + nh, x : x + nw] = fg
    cv2.imwrite(str(dest), bg)


def cover_exact(path: Path, width: int, height: int) -> None:
    """Force an image to exactly width x height (scale to cover, centre crop). In place."""
    img = _read(path)
    h, w = img.shape[:2]
    if (w, h) == (width, height):
        return
    cover = max(width / w, height / h)
    img = cv2.resize(img, (max(width, round(w * cover)), max(height, round(h * cover))), interpolation=cv2.INTER_LANCZOS4)
    y0, x0 = (img.shape[0] - height) // 2, (img.shape[1] - width) // 2
    cv2.imwrite(str(path), img[y0 : y0 + height, x0 : x0 + width])
