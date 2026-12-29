"""Gutter-based comic panel detection with reading-order sorting."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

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
) -> list[dict]:
    """Crop one page into panel PNGs. Returns one record per panel, in reading order."""
    img = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  ! could not read {page_path.name}, skipping")
        return []
    boxes = sort_reading_order(detect_panels(img, min_area), rtl=rtl)

    panels_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = panels_dir / "_debug"
    debug_dir.mkdir(exist_ok=True)
    debug = img.copy()

    records = []
    for i, (x, y, bw, bh) in enumerate(boxes, start=1):
        out = panels_dir / f"p{page_no:04d}_panel{i:02d}.png"
        cv2.imwrite(str(out), img[y : y + bh, x : x + bw])
        cv2.rectangle(debug, (x, y), (x + bw, y + bh), (0, 0, 255), max(2, img.shape[1] // 300))
        cv2.putText(debug, str(i), (x + 12, y + 12 + img.shape[1] // 25), cv2.FONT_HERSHEY_SIMPLEX,
                    img.shape[1] / 600, (0, 0, 255), max(2, img.shape[1] // 300))
        records.append({
            "page": page_no,
            "panel": i,
            "panels_on_page": len(boxes),
            "panel_path": out.as_posix(),
            **(extra or {}),
        })
    cv2.imwrite(str(debug_dir / f"p{page_no:04d}.jpg"), debug)
    return records
