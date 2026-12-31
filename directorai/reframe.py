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


GREY = 128  # the bars an outpaint graph is asked to paint over


def pad_canvas(fitted: Path, dest: Path, width: int, height: int, left: int, top: int) -> None:
    """The fitted panel on a width x height canvas, with plain grey where there is no picture yet."""
    img = _read(fitted)
    canvas = np.full((height, width, 3), GREY, np.uint8)
    canvas[top : top + img.shape[0], left : left + img.shape[1]] = img
    cv2.imwrite(str(dest), canvas)


def same_picture(extended: Path, fitted: Path, left: int, top: int) -> float:
    """How well the panel survived inside an extended frame: 1.0 = untouched, near 0 = a different picture.

    Compares small grey copies, so a slightly different rendering of the same drawing still scores
    high while a panel that was moved, shrunk or redrawn does not."""
    src, out = _read(fitted), _read(extended)
    h, w = src.shape[:2]
    inside = out[top : top + h, left : left + w]
    if inside.shape[:2] != (h, w):
        return 0.0
    size = (96, max(8, round(96 * h / w)))
    a, b = (cv2.cvtColor(cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
            for x in (src, inside))
    if a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def lock_panel(extended: Path, fitted: Path, left: int, top: int, right: int, bottom: int) -> None:
    """Put the panel's own pixels back into an extended frame, blended over a narrow strip at the
    edges that touch generated picture. In place: whatever the model did, the panel is as drawn."""
    src, out = _read(fitted), _read(extended)
    h, w = src.shape[:2]
    mask = np.ones((h, w), np.float32)
    for pad, axis, start in ((left, 1, True), (right, 1, False), (top, 0, True), (bottom, 0, False)):
        n = min(pad, max(w, h) // 60, (w if axis else h) // 4)
        if n < 2:
            continue
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        ramp = ramp if start else ramp[::-1]
        index = slice(0, n) if start else slice(-n, None)
        if axis:
            mask[:, index] *= ramp[None, :]
        else:
            mask[index, :] *= ramp[:, None]
    region = out[top : top + h, left : left + w].astype(np.float32)
    mask = mask[:, :, None]
    out[top : top + h, left : left + w] = (src.astype(np.float32) * mask + region * (1 - mask)).round().astype(np.uint8)
    cv2.imwrite(str(extended), out)
