"""Collect comic pages from loose images, CBZ, CBR and PDF into one ordered folder."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SCRIPT_EXTS = {".txt", ".md", ".docx"}


def natural_key(name: str) -> list:
    """Sort 'page2' before 'page10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _is_page(name: str) -> bool:
    p = Path(name)
    return (
        p.suffix.lower() in IMAGE_EXTS
        and not name.startswith("__MACOSX")
        and not p.name.startswith(".")
    )


def parse_page_list(items, what: str = "page list") -> set[int]:
    """[3, "12-14"] -> {3, 12, 13, 14}. Page numbers are 1-based."""
    out: set[int] = set()
    for item in items or ():
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", str(item))
        if isinstance(item, bool) or not m:
            raise ValueError(f"{what}: {item!r} is not a page number or a range like \"12-14\"")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if lo < 1 or hi < lo:
            raise ValueError(f"{what}: {item!r} is not a valid page range")
        out.update(range(lo, hi + 1))
    return out


def parse_spread_list(items) -> set[int]:
    """[8, "20-21"] -> {8, 20}: the left-hand page number of each spread."""
    out: set[int] = set()
    for item in items or ():
        pages = sorted(parse_page_list([item], "spread_pages"))
        if len(pages) > 2:
            raise ValueError(f"spread_pages: {item!r} must be one page number (the left page) or a pair like \"8-9\"")
        out.add(pages[0])
    return out


def _trim(n: int, skip_front: int, skip_back: int, name: str) -> range:
    """Indices of the story pages of an n-page book, without the cover pages."""
    if skip_front + skip_back == 0:
        return range(n)
    if n <= skip_front + skip_back:
        print(f"[ingest] {name}: only {n} pages, too few to drop covers from; keeping all of them")
        return range(n)
    parts = [f"first {skip_front}"] * bool(skip_front) + [f"last {skip_back}"] * bool(skip_back)
    print(f"[ingest] {name}: {n} pages, skipping the {' and '.join(parts)} (covers); using pages "
          f"{skip_front + 1}-{n - skip_back}")
    return range(skip_front, n - skip_back)


@dataclass
class _Entry:
    label: str              # source file name
    book_page: int | None   # 1-based page number inside a PDF/CBZ/CBR; None for loose images
    ext: str
    data: bytes

    @property
    def source(self) -> str:
        return f"{self.label} p{self.book_page}" if self.book_page else self.label


def _decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _is_wide(img) -> bool:
    """A single image that already holds a whole spread (landscape)."""
    return img is not None and img.shape[1] > img.shape[0] * 1.2


def looks_like_spread(left, right) -> bool:
    """True when the art at the right edge of `left` continues at the left edge of `right`.

    Pages with a blank margin at the shared edge never match; neither do two
    unrelated full-bleed pages, whose edges do not line up.
    """
    if left is None or right is None or _is_wide(left) or _is_wide(right):
        return False
    ar_l, ar_r = left.shape[1] / left.shape[0], right.shape[1] / right.shape[0]
    if abs(ar_l - ar_r) > 0.05 * ar_l:
        return False

    def profile(img, cols: slice):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (400, 600), interpolation=cv2.INTER_AREA).astype(np.float32)
        return cv2.blur(gray[:, cols].mean(axis=1).reshape(-1, 1), (1, 9)).ravel()

    a, b = profile(left, slice(-4, -1)), profile(right, slice(1, 4))
    if a.std() < 15 or b.std() < 15:  # blank margin or flat colour: no evidence
        return False
    return float(np.corrcoef(a, b)[0, 1]) > 0.7 and float(np.abs(a - b).mean()) < 25


def _join(left, right):
    h = max(left.shape[0], right.shape[0])
    fit = lambda im: im if im.shape[0] == h else cv2.resize(
        im, (round(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_LANCZOS4)
    return np.hstack([fit(left), fit(right)])


def _entries(input_dir: Path, skip_front: int, skip_back: int, skip: set[int]) -> Iterator[_Entry]:
    def book_pages(n: int, name: str) -> Iterator[int]:
        kept = _trim(n, skip_front, skip_back, name)
        dropped = sorted(p for p in skip if p - 1 in kept)
        if dropped:
            print(f"[ingest] {name}: skipping page(s) {', '.join(map(str, dropped))} (skip_pages)")
        outside = sorted(p for p in skip if p > n)
        if outside:
            print(f"[ingest] {name}: skip_pages {outside} are beyond its {n} pages; ignored")
        return (i for i in kept if i + 1 not in skip)

    def from_archive(archive, item: Path) -> Iterator[_Entry]:
        names = sorted((n for n in archive.namelist() if _is_page(n)), key=natural_key)
        for i in book_pages(len(names), item.name):
            yield _Entry(item.name, i + 1, Path(names[i]).suffix.lower(), archive.read(names[i]))

    for item in sorted(input_dir.iterdir(), key=lambda p: natural_key(p.name)):
        ext = item.suffix.lower()
        if item.is_dir():
            for img in sorted(item.rglob("*"), key=lambda p: natural_key(str(p))):
                if img.is_file() and _is_page(img.name):
                    yield _Entry(f"{item.name}/{img.name}", None, img.suffix.lower(), img.read_bytes())
        elif ext in IMAGE_EXTS:
            yield _Entry(item.name, None, ext, item.read_bytes())
        elif ext == ".cbz":
            with zipfile.ZipFile(item) as zf:
                yield from from_archive(zf, item)
        elif ext == ".cbr":
            try:
                import rarfile
            except ImportError as e:
                raise RuntimeError(
                    f"{item.name}: reading .cbr needs `pip install rarfile` plus the "
                    "unrar or 7z program on PATH (or re-pack the archive as .cbz)."
                ) from e
            with rarfile.RarFile(item) as rf:
                yield from from_archive(rf, item)
        elif ext == ".pdf":
            import pymupdf

            with pymupdf.open(item) as doc:
                for i in book_pages(doc.page_count, item.name):
                    yield _Entry(item.name, i + 1, ".png", doc[i].get_pixmap(dpi=200).tobytes("png"))


def extract_pages(
    input_dir: Path,
    pages_dir: Path,
    skip_front: int = 0,
    skip_back: int = 0,
    skip_pages=(),
    spread_pages=(),
    detect_spreads: bool = False,
) -> list[Path]:
    """Copy / extract every page into pages_dir as page_0001.ext, in reading order.

    skip_front / skip_back drop that many pages from the start and end of each
    whole-book file (PDF, CBZ, CBR); skip_pages drops individual pages of it
    (ads), numbered as in the file itself, page 1 being the front cover.
    Loose images and folders are never skipped.

    Two facing pages are joined into one image when the left one is listed in
    spread_pages, or when detect_spreads is on and the art runs across the fold.

    Details of every output page are written to pages_dir/pages.json.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    skip, spreads = parse_page_list(skip_pages, "skip_pages"), parse_spread_list(spread_pages)
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    pages_dir.mkdir(parents=True)

    meta: list[dict] = []
    out: list[Path] = []
    story_page = 0
    used_spreads: set[int] = set()

    def emit(source: str, ext: str, data: bytes, n_story: int, spread: bool) -> None:
        nonlocal story_page
        path = pages_dir / f"page_{len(out) + 1:04d}{ext}"
        path.write_bytes(data)
        out.append(path)
        meta.append({"file": path.name, "source": source, "spread": spread,
                     "script_pages": list(range(story_page + 1, story_page + n_story + 1))})
        story_page += n_story

    def emit_single(entry: _Entry, img) -> None:
        wide = _is_wide(img)
        if wide:
            print(f"[ingest] spread: {entry.source} is a double-width page")
        emit(entry.source, entry.ext, entry.data, 2 if wide else 1, wide)

    pending: tuple[_Entry, object] | None = None
    for entry in _entries(input_dir, skip_front, skip_back, skip):
        img = _decode(entry.data)
        if pending is not None:
            prev, prev_img = pending
            facing = prev.label == entry.label and prev.book_page and entry.book_page == prev.book_page + 1
            manual = bool(facing and prev.book_page in spreads)
            consecutive = facing or (prev.book_page is None and entry.book_page is None)
            auto = detect_spreads and consecutive and looks_like_spread(prev_img, img)
            if (manual or auto) and prev_img is not None and img is not None:
                if manual:
                    used_spreads.add(prev.book_page)
                source = f"{prev.source}-{entry.book_page}" if facing else f"{prev.source} + {entry.source}"
                print(f"[ingest] spread: {source} joined ({'listed in spread_pages' if manual else 'auto-detected'})")
                ok, png = cv2.imencode(".png", _join(prev_img, img))
                emit(source, ".png", png.tobytes(), 2, True)
                pending = None
                continue
            emit_single(prev, prev_img)
        pending = (entry, img)
    if pending is not None:
        emit_single(*pending)

    if unused := sorted(spreads - used_spreads):
        print(f"[ingest] WARNING: spread_pages {unused} not joined: that page or the one after it "
              "is skipped, missing, or not in a PDF/CBZ/CBR")
    (pages_dir / "pages.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_page_meta(pages_dir: Path) -> list[dict]:
    return json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_docx(path: Path) -> str:
    """Plain text of a Word document: one line per paragraph, table cells separated by tabs."""
    import xml.etree.ElementTree as ET

    try:
        with zipfile.ZipFile(path) as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
        raise RuntimeError(f"{path.name} could not be read as a Word document ({e.__class__.__name__}). "
                           "Re-save it as .docx from Word, or as plain text.") from e

    def text_of(par) -> str:
        out = []
        for el in par.iter():
            if el.tag == _W + "t":
                out.append(el.text or "")
            elif el.tag == _W + "tab":
                out.append("\t")
            elif el.tag in (_W + "br", _W + "cr"):
                out.append("\n")
        return "".join(out)

    lines = []
    body = root.find(_W + "body")
    for block in (body if body is not None else root):
        if block.tag == _W + "p":
            lines.append(text_of(block))
        elif block.tag == _W + "tbl":
            for row in block.iter(_W + "tr"):
                cells = ["\n".join(text_of(p) for p in cell.iter(_W + "p")) for cell in row.iter(_W + "tc")]
                lines.append("\t".join(c.strip() for c in cells))
    return "\n".join(lines)


def read_script(input_dir: Path) -> str:
    """Concatenate every .txt/.md/.docx file in the input folder (natural order)."""
    files = sorted(
        # "~$name.docx" is the lock file Word keeps next to an open document
        (p for p in input_dir.iterdir()
         if p.is_file() and p.suffix.lower() in SCRIPT_EXTS and not p.name.startswith("~$")),
        key=lambda p: natural_key(p.name),
    )
    return "\n\n".join(read_docx(p) if p.suffix.lower() == ".docx" else p.read_text(encoding="utf-8", errors="replace")
                       for p in files)
