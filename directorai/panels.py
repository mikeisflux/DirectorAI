"""Comic panel detection (vision model, with a gutter-based fallback) and reading-order sorting."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import requests

Box = tuple[int, int, int, int]  # x, y, w, h

_WORK_SIDE = 1200  # detect on a downscaled copy so kernels behave the same on any scan size


def detect_panels(img: np.ndarray, min_area: float = 0.035) -> list[Box]:
    """Return panel boxes (unordered) in full-resolution pixel coordinates."""
    h, w = img.shape[:2]
    scale = min(1.0, _WORK_SIDE / max(h, w))
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    sh, sw = gray.shape

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) < 127:  # dark gutters
        mask = (gray > 30).astype(np.uint8) * 255
    else:  # light gutters
        mask = (gray < 235).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    # Fill every outer shape solid so white panel interiors count as panel...
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    # ...then erode away thin bridges (speech-bubble tails, art crossing a gutter).
    k = max(3, int(sw * 0.012)) | 1
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[Box] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < min_area * sw * sh or bw < 0.06 * sw or bh < 0.04 * sh:
            continue
        boxes.append((x, y, bw, bh))

    # Splash / borderless page: nothing found, or one blob swallowing the page.
    if not boxes or (len(boxes) == 1 and boxes[0][2] * boxes[0][3] > 0.9 * sw * sh):
        return [(0, 0, w, h)]

    inv = 1.0 / scale
    out = []
    for x, y, bw, bh in boxes:
        x0, y0 = int(x * inv), int(y * inv)
        x1, y1 = min(w, int(round((x + bw) * inv))), min(h, int(round((y + bh) * inv)))
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out


_VLM_PAGE_PROMPT = (
    "This is one comic book page. Detect every story panel (each separate framed picture). "
    "Ignore speech bubbles, captions and sound effects. Output ONLY a JSON list, in reading order, "
    'like [{"bbox_2d": [x1, y1, x2, y2], "label": "panel"}].')
_VLM_CROP_PROMPT = (
    "This picture was cut from a comic book page. It may be ONE panel, or SEVERAL panels separated by borders or gutters. "
    "Detect every separate framed panel. Ignore speech bubbles, captions, sound effects, and lines that are part of the "
    'artwork such as windows. Output ONLY a JSON list like [{"bbox_2d": [x1, y1, x2, y2], "label": "panel"}].')
_VLM_PIXELS = 728 * 1148  # Qwen2.5-VL answers in the pixel grid of the image it is given; this size is not resized again


def _area(b: Box) -> int:
    return b[2] * b[3]


def _overlap(a: Box, b: Box) -> int:
    return (max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
            * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])))


def _ask_boxes(img: np.ndarray, prompt: str, ollama_url: str, model: str, timeout: int) -> list[Box]:
    """One grounding call. Boxes come back in the pixel coordinates of img."""
    h, w = img.shape[:2]
    s = (_VLM_PIXELS / (w * h)) ** 0.5
    sw, sh = max(28, round(w * s / 28) * 28), max(28, round(h * s / 28) * 28)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    payload = {"model": model, "stream": False, "options": {"temperature": 0},
               "messages": [{"role": "user", "content": prompt,
                             "images": [base64.b64encode(cv2.imencode(".png", small)[1]).decode("ascii")]}]}
    resp = requests.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    found = re.search(r"\[.*\]", resp.json()["message"]["content"], re.S)
    boxes: list[Box] = []
    for item in json.loads(found.group(0)) if found else []:
        try:
            x1, y1, x2, y2 = (float(v) for v in item["bbox_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = sorted((min(max(x1, 0), sw), min(max(x2, 0), sw)))
        y1, y2 = sorted((min(max(y1, 0), sh), min(max(y2, 0), sh)))
        if x2 - x1 > 5 and y2 - y1 > 5:
            x, y = int(x1 * w / sw), int(y1 * h / sh)
            boxes.append((x, y, int(x2 * w / sw) - x, int(y2 * h / sh) - y))
    return boxes


def detect_panels_vlm(img: np.ndarray, ollama_url: str, model: str, min_area: float = 0.035,
                      timeout: int = 300) -> list[Box] | None:
    """Ask a grounding vision model (Qwen2.5-VL via Ollama) for the panel boxes.

    Works on painted or glowing gutters, where the gutter-based detector cannot. Each box is
    looked at a second time on its own, because the model sometimes returns a whole row of
    panels as one. Returns None when the model is unreachable or gives nothing usable.
    """
    h, w = img.shape[:2]
    try:
        first = _ask_boxes(img, _VLM_PAGE_PROMPT, ollama_url, model, timeout)
        boxes: list[Box] = []
        for b in first:
            parts = (_ask_boxes(img[b[1]:b[1] + b[3], b[0]:b[0] + b[2]], _VLM_CROP_PROMPT, ollama_url, model, timeout)
                     if _area(b) > 0.08 * w * h else [])
            tiles = (len(parts) >= 2 and all(_area(p) >= 0.15 * _area(b) for p in parts)
                     and sum(map(_area, parts)) >= 0.75 * _area(b)
                     and all(_overlap(p, q) < 0.1 * min(_area(p), _area(q)) for i, p in enumerate(parts) for q in parts[i + 1:]))
            boxes += [(b[0] + p[0], b[1] + p[1], p[2], p[3]) for p in parts] if tiles else [b]
    except (requests.RequestException, KeyError, ValueError):
        return None
    boxes = [b for b in boxes if _area(b) >= min_area * w * h and b[2] >= 0.06 * w and b[3] >= 0.04 * h]
    # drop a box that mostly repeats a bigger one
    boxes = [b for b in boxes if not any(o is not b and _area(o) >= _area(b) and _overlap(b, o) > 0.8 * _area(b)
                                         and (_area(o) > _area(b) or boxes.index(o) < boxes.index(b)) for o in boxes)]
    return boxes or None


def sort_reading_order(boxes: list[Box], rtl: bool = False) -> list[Box]:
    """Group boxes into rows by vertical overlap, then order within each row."""
    rows: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: (b[1], b[0])):
        cy = box[1] + box[3] / 2
        for row in rows:
            top = min(b[1] for b in row)
            bottom = min(b[1] + b[3] for b in row)  # shortest panel defines the row band
            if top <= cy <= bottom:
                row.append(box)
                break
        else:
            rows.append([box])
    ordered: list[Box] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: (-b[0] if rtl else b[0], b[1])))
    return ordered


def slice_page(
    page_path: Path,
    page_no: int,
    panels_dir: Path,
    min_area: float = 0.035,
    rtl: bool = False,
    extra: dict | None = None,
    vision: tuple[str, str] | None = None,
    boxes: list[Box] | None = None,
) -> list[dict]:
    """Crop one page into panel PNGs. Returns one record per panel, in reading order.

    vision is (ollama_url, model): panels are then found by the vision model, and the
    gutter-based detector is only used when that fails. boxes, when given, are used as they
    are (drawn by hand, or kept from an earlier run) and nothing is detected.
    A panel file whose picture did not change is not rewritten, so work made from it stays valid.
    """
    img = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  ! could not read {page_path.name}, skipping")
        return []
    if boxes:
        ph, pw = img.shape[:2]
        boxes = [(max(0, x), max(0, y), min(pw - max(0, x), bw), min(ph - max(0, y), bh)) for x, y, bw, bh in boxes]
        boxes = [b for b in boxes if b[2] > 4 and b[3] > 4]
    if not boxes:
        found = detect_panels_vlm(img, vision[0], vision[1], min_area) if vision else None
        if vision and found is None:
            print(f"  ! {page_path.name}: vision model gave no panels, using gutter detection")
        boxes = found or detect_panels(img, min_area)
    boxes = sort_reading_order(boxes, rtl=rtl)

    panels_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = panels_dir / "_debug"
    debug_dir.mkdir(exist_ok=True)
    debug = img.copy()

    records = []
    for i, (x, y, bw, bh) in enumerate(boxes, start=1):
        out = panels_dir / f"p{page_no:04d}_panel{i:02d}.png"
        data = cv2.imencode(".png", img[y : y + bh, x : x + bw])[1].tobytes()
        if not out.exists() or out.read_bytes() != data:
            out.write_bytes(data)
        cv2.rectangle(debug, (x, y), (x + bw, y + bh), (0, 0, 255), max(2, img.shape[1] // 300))
        cv2.putText(debug, str(i), (x + 12, y + 12 + img.shape[1] // 25), cv2.FONT_HERSHEY_SIMPLEX,
                    img.shape[1] / 600, (0, 0, 255), max(2, img.shape[1] // 300))
        records.append({
            "page": page_no,
            "panel": i,
            "panels_on_page": len(boxes),
            "panel_path": out.as_posix(),
            "box": [x, y, bw, bh],
            **(extra or {}),
        })
    cv2.imwrite(str(debug_dir / f"p{page_no:04d}.jpg"), debug)
    return records
